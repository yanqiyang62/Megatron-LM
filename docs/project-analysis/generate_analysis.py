#!/usr/bin/env python3
"""Build the reproducible data snapshot and report manifest for Megatron-LM.

The script intentionally uses only the Python standard library. Repository
activity is read from local Git history; live GitHub and roadmap observations
are a dated, manually reviewed snapshot documented in SOURCE_NOTES.md.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SNAPSHOT_DATE = date(2026, 7, 14)
GENERATED_AT = "2026-07-14T12:00:00Z"
CURRENT_START = date(2025, 7, 1)
CURRENT_END = date(2026, 6, 30)
PRIOR_START = date(2024, 7, 1)
PRIOR_END = date(2025, 6, 30)
TITLE = "Megatron-LM 项目深度体检"

CODE_EXTENSIONS = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".pyi"}
TEXT_EXTENSIONS = CODE_EXTENSIONS | {".html", ".md", ".rst", ".sh", ".toml", ".yaml", ".yml"}

AREA_LABELS = {
    "tests_ci": "测试与 CI",
    "transformer_models": "Transformer 与模型",
    "distributed_optimizer": "分布式与优化器",
    "inference_rl": "推理、RL 与重分片",
    "training_runtime": "训练运行时",
    "data_checkpoint": "数据与检查点",
    "examples_docs": "示例与文档",
    "build_tools": "构建与工具",
    "other": "其他",
}

LIVE_GITHUB = {
    "as_of": "2026-07-14",
    "stars": 17100,
    "forks": 4200,
    "open_issues": 378,
    "open_pull_requests": 640,
    "latest_release": "0.18.0",
    "latest_release_date": "2026-06-23",
}


def git(*args: str) -> str:
    """Run a read-only Git command and return UTF-8 text."""

    result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout


def pct_change(current: int | float, prior: int | float) -> float | None:
    if not prior:
        return None
    return (current - prior) / prior


def month_range(start: date, end: date) -> list[str]:
    months: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return months


def tracked_files() -> list[str]:
    return [line for line in git("ls-tree", "-r", "--name-only", "HEAD").splitlines() if line]


def safe_line_count(relative_path: str) -> int:
    path = ROOT / relative_path
    if not path.is_file():
        return 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def file_inventory(files: list[str]) -> tuple[list[dict], list[dict], dict]:
    top_files: Counter[str] = Counter()
    top_code_lines: Counter[str] = Counter()
    top_text_lines: Counter[str] = Counter()
    core_modules: Counter[str] = Counter()

    for relative in files:
        parts = relative.split("/")
        top = parts[0]
        top_files[top] += 1
        suffix = Path(relative).suffix.lower()
        if suffix in TEXT_EXTENSIONS:
            lines = safe_line_count(relative)
            top_text_lines[top] += lines
            if suffix in CODE_EXTENSIONS:
                top_code_lines[top] += lines
        if relative.startswith("megatron/core/"):
            module = parts[2] if len(parts) > 3 else "core 根目录"
            core_modules[module] += 1

    top_level_rows = [
        {
            "area": area,
            "tracked_files": count,
            "code_lines": top_code_lines[area],
            "reviewable_text_lines": top_text_lines[area],
        }
        for area, count in top_files.most_common()
    ]
    module_rows = [
        {"module": module, "files": count} for module, count in core_modules.most_common(15)
    ]

    test_assets = [
        {
            "asset": "功能测试 golden JSON",
            "count": sum(
                1
                for path in files
                if path.startswith("tests/")
                and Path(path).name.startswith("golden_values")
                and path.endswith(".json")
            ),
            "definition": "tests/ 下文件名以 golden_values 开头的 JSON",
        },
        {
            "asset": "单元测试 Python 文件",
            "count": sum(
                1 for path in files if path.startswith("tests/unit_tests/") and path.endswith(".py")
            ),
            "definition": "tests/unit_tests/**/*.py",
        },
        {
            "asset": "功能测试 model_config",
            "count": sum(
                1
                for path in files
                if path.startswith("tests/functional_tests/test_cases/")
                and path.endswith("/model_config.yaml")
            ),
            "definition": "每个功能测试用例的 model_config.yaml",
        },
        {
            "asset": "共享测试 recipes",
            "count": sum(
                1
                for path in files
                if path.startswith("tests/test_utils/recipes/")
                and Path(path).suffix in {".yaml", ".yml"}
            ),
            "definition": "tests/test_utils/recipes 下 YAML",
        },
        {
            "asset": "GitHub Actions 工作流",
            "count": sum(
                1
                for path in files
                if path.startswith(".github/workflows/") and Path(path).suffix in {".yaml", ".yml"}
            ),
            "definition": ".github/workflows 下 YAML",
        },
    ]

    summary = {
        "tracked_files": len(files),
        "megatron_files": top_files["megatron"],
        "test_files": top_files["tests"],
        "examples_files": top_files["examples"],
        "docs_files": top_files["docs"],
        "core_files": sum(core_modules.values()),
        "python_lines_megatron": sum(
            safe_line_count(path)
            for path in files
            if path.startswith("megatron/") and path.endswith(".py")
        ),
    }
    return top_level_rows, module_rows, {"assets": test_assets, "summary": summary}


def parse_commits_with_paths() -> list[dict]:
    raw = git(
        "log",
        f"--since={PRIOR_START.isoformat()} 00:00:00",
        f"--until={CURRENT_END.isoformat()} 23:59:59",
        "--date=short",
        "--format=@@COMMIT@@%H\t%ae\t%an\t%cs",
        "--name-only",
    )
    records: list[dict] = []
    current: dict | None = None
    for line in raw.splitlines():
        if line.startswith("@@COMMIT@@"):
            if current is not None:
                records.append(current)
            values = line[len("@@COMMIT@@") :].split("\t", 3)
            if len(values) != 4:
                raise RuntimeError(f"Unexpected Git log record: {line!r}")
            current = {
                "sha": values[0],
                "email": values[1].strip().lower(),
                "name": values[2].strip(),
                "date": values[3],
                "paths": [],
            }
        elif current is not None and line.strip():
            current["paths"].append(line.strip())
    if current is not None:
        records.append(current)
    return records


def classify_path(path: str) -> set[str]:
    labels: set[str] = set()
    if path.startswith(("tests/", ".github/", ".gitlab/")):
        labels.add("tests_ci")
    if path.startswith(
        ("megatron/core/transformer/", "megatron/core/models/", "megatron/core/ssm/")
    ):
        labels.add("transformer_models")
    if path.startswith(
        (
            "megatron/core/distributed/",
            "megatron/core/optimizer/",
            "megatron/core/tensor_parallel/",
            "megatron/core/pipeline_parallel/",
        )
    ) or path in {"megatron/core/parallel_state.py", "megatron/core/process_groups_config.py"}:
        labels.add("distributed_optimizer")
    if (
        path.startswith(("megatron/core/inference/", "megatron/core/resharding/", "megatron/rl/"))
        or path == "train_rl.py"
    ):
        labels.add("inference_rl")
    if path.startswith("megatron/training/") or path in {
        "pretrain_gpt.py",
        "pretrain_bert.py",
        "pretrain_t5.py",
        "pretrain_mimo.py",
        "model_provider.py",
        "builders.py",
    }:
        labels.add("training_runtime")
    if path.startswith(
        (
            "megatron/core/datasets/",
            "megatron/core/tokenizers/",
            "megatron/core/dist_checkpointing/",
            "tools/checkpoint/",
            "tools/run_text_generation_server.py",
        )
    ) or path.startswith("tools/preprocess"):
        labels.add("data_checkpoint")
    if path.startswith(("examples/", "docs/")):
        labels.add("examples_docs")
    if path.startswith(("docker/", "tools/", "scripts/")) or path in {
        "pyproject.toml",
        "uv.lock",
        "setup.py",
        "setup.cfg",
    }:
        labels.add("build_tools")
    return labels or {"other"}


def in_window(record: dict, start: date, end: date) -> bool:
    commit_date = date.fromisoformat(record["date"])
    return start <= commit_date <= end


def is_bot(record: dict) -> bool:
    marker = f"{record['name']} {record['email']}".lower()
    return any(
        token in marker
        for token in (
            "[bot]",
            "dependabot",
            "github-actions",
            "copy-pr-bot",
            "mergify",
            "renovate",
            "bot@",
            "-bot@",
        )
    )


def window_analysis(records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    windows = {
        "本期：2025-07 至 2026-06": [
            row for row in records if in_window(row, CURRENT_START, CURRENT_END)
        ],
        "上期：2024-07 至 2025-06": [
            row for row in records if in_window(row, PRIOR_START, PRIOR_END)
        ],
    }

    area_counts: dict[str, Counter[str]] = {}
    for label, rows in windows.items():
        counts: Counter[str] = Counter()
        for row in rows:
            touched: set[str] = set()
            for path in row["paths"]:
                touched.update(classify_path(path))
            counts.update(touched)
        area_counts[label] = counts

    current_label, prior_label = list(windows)
    ordered_areas = sorted(
        AREA_LABELS, key=lambda key: area_counts[current_label][key], reverse=True
    )
    area_rows: list[dict] = []
    for key in ordered_areas:
        area_rows.extend(
            [
                {
                    "area": AREA_LABELS[key],
                    "period": current_label,
                    "commits": area_counts[current_label][key],
                },
                {
                    "area": AREA_LABELS[key],
                    "period": prior_label,
                    "commits": area_counts[prior_label][key],
                },
            ]
        )

    current_records = windows[current_label]
    human_records = [row for row in current_records if not is_bot(row)]
    identity_counts = Counter(row["email"] for row in human_records)
    names: dict[str, Counter[str]] = defaultdict(Counter)
    for row in human_records:
        names[row["email"]][row["name"]] += 1

    labels_seen: Counter[str] = Counter()
    contributor_rows: list[dict] = []
    for identity, count in identity_counts.most_common(8):
        display_name = names[identity].most_common(1)[0][0] or "未命名身份"
        labels_seen[display_name] += 1
        if labels_seen[display_name] > 1:
            display_name = f"{display_name}（身份 {labels_seen[display_name]}）"
        contributor_rows.append(
            {
                "identity": display_name,
                "commits": count,
                "share_of_human_commits": count / len(human_records) if human_records else 0,
            }
        )

    top_10_share = (
        sum(value for _, value in identity_counts.most_common(10)) / len(human_records)
        if human_records
        else 0
    )
    current_count = len(current_records)
    prior_count = len(windows[prior_label])
    summary = {
        "current_commits": current_count,
        "prior_commits": prior_count,
        "commit_growth": pct_change(current_count, prior_count),
        "human_authored_commits": len(human_records),
        "non_bot_author_identities": len(identity_counts),
        "top_10_identity_share": top_10_share,
        "current_label": current_label,
        "prior_label": prior_label,
    }
    return area_rows, contributor_rows, summary


def monthly_activity() -> list[dict]:
    dates = [
        line.strip()
        for line in git(
            "log",
            "--since=2023-01-01 00:00:00",
            f"--until={SNAPSHOT_DATE.isoformat()} 23:59:59",
            "--format=%cs",
        ).splitlines()
        if line.strip()
    ]
    counts = Counter(value[:7] for value in dates)
    return [
        {
            "month": f"{month}-01",
            "month_label": month,
            "commits": counts[month],
            "period_status": "月内截至 07-14" if month == "2026-07" else "完整月",
        }
        for month in month_range(date(2023, 1, 1), SNAPSHOT_DATE)
    ]


def lifetime_summary() -> dict:
    raw_dates = [
        line.strip()
        for line in git("log", "--reverse", "--format=%cs").splitlines()
        if line.strip()
    ]
    return {
        "lifetime_commits": len(raw_dates),
        "first_commit_date": raw_dates[0],
        "latest_commit_date": raw_dates[-1],
        "head": git("rev-parse", "HEAD").strip(),
        "head_short": git("rev-parse", "--short", "HEAD").strip(),
        "head_subject": git("log", "-1", "--format=%s").strip(),
    }


def release_cadence() -> tuple[list[dict], dict]:
    pattern = re.compile(r"^core_v(0\.(?:13|14|15|16|17|18)\.0)$")
    releases: list[tuple[tuple[int, ...], str, date]] = []
    raw = git("for-each-ref", "refs/tags/core_v*", "--format=%(refname:short)|%(creatordate:short)")
    for line in raw.splitlines():
        tag, created = line.split("|", 1)
        match = pattern.match(tag)
        if match:
            version = match.group(1)
            releases.append(
                (
                    tuple(int(part) for part in version.split(".")),
                    version,
                    date.fromisoformat(created),
                )
            )
    releases.sort()
    rows: list[dict] = []
    gaps: list[int] = []
    previous: date | None = None
    for _, version, released in releases:
        gap = (released - previous).days if previous else None
        if gap is not None:
            gaps.append(gap)
        rows.append(
            {"version": version, "tag_date": released.isoformat(), "days_since_previous_minor": gap}
        )
        previous = released
    median_gap = sorted(gaps)[len(gaps) // 2] if gaps else None
    return rows, {
        "median_minor_release_gap_days": median_gap,
        "latest_minor_release_gap_days": gaps[-1] if gaps else None,
        "release_count": len(rows),
    }


def roadmap_rows() -> list[dict]:
    return [
        {
            "theme": "MoE 与新模型架构",
            "current_status": "DeepSeek/Qwen/Kimi/Mixtral 已形成主线能力；DeepSeek-V4 组件分阶段进入 dev",
            "evidence": "#4815、#4468",
            "next_6_12_months": "长上下文、FP4/FP8、Muon 与专用融合继续成熟",
            "confidence": "高：官方 tracker",
        },
        {
            "theme": "并行与通信重叠",
            "current_status": "FSDP、A2A、DeepEP、NCCL EP、动态 CP 并行推进",
            "evidence": "#4815",
            "next_6_12_months": "围绕 Blackwell 的吞吐、显存与扩展效率继续优化",
            "confidence": "高：官方季度路线图",
        },
        {
            "theme": "配置与进程组显式化",
            "current_status": "正在减少全局状态，并向显式配置/ProcessGroupCollection 迁移",
            "evidence": "#4003 与仓库贡献约束",
            "next_6_12_months": "配置统一、训练循环模块化、库边界更清晰",
            "confidence": "中高：路线图 + 代码约束",
        },
        {
            "theme": "训练—推理—后训练平台化",
            "current_status": "Core 已覆盖训练、推理、重分片、后训练和 RL，但成熟度不完全一致",
            "evidence": "本地模块结构与近期变更",
            "next_6_12_months": "跨阶段模型/检查点衔接和支持等级将成为治理重点",
            "confidence": "中：基于结构与趋势推断",
        },
        {
            "theme": "Bridge 与生态收敛",
            "current_status": "官方路线图要求与 Bridge 配置统一；新模型示例已通过 Bridge 暴露",
            "evidence": "#4003、#4468",
            "next_6_12_months": "用户入口可能进一步从底层参数堆栈迁向可组合配置与配方",
            "confidence": "中高：路线图 + 示例",
        },
    ]


def release_layer_rows(head_short: str) -> list[dict]:
    return [
        {
            "layer": "稳定发布",
            "version": "Megatron Core 0.18.0",
            "as_of": "2026-06-23",
            "meaning": "面向使用者的最近正式版本；适合作为可复现依赖边界",
        },
        {
            "layer": "本地 main 快照",
            "version": f"0.19.0 @ {head_short}",
            "as_of": "2026-07-10",
            "meaning": "已进入下一版本周期，不应与 0.18.0 的稳定能力清单混用",
        },
        {
            "layer": "dev / tracker",
            "version": "按能力逐项 Ready in Dev / In progress",
            "as_of": "2026-07-14",
            "meaning": "路线图状态，不等于 main 已稳定，也不等于正式发布",
        },
    ]


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_artifact(data: dict) -> dict:
    summary = data["summary"]
    activity = summary["activity"]
    inventory = summary["inventory"]
    releases = summary["releases"]
    growth = activity["commit_growth"] or 0
    growth_text = f"{growth:+.1%}"
    test_to_product = inventory["test_files"] / inventory["megatron_files"]
    current_area = {
        row["area"]: row["commits"]
        for row in data["datasets"]["area_comparison"]
        if row["period"].startswith("本期")
    }
    prior_area = {
        row["area"]: row["commits"]
        for row in data["datasets"]["area_comparison"]
        if row["period"].startswith("上期")
    }
    area_deltas = sorted(
        ((area, current_area.get(area, 0) - prior_area.get(area, 0)) for area in current_area),
        key=lambda item: item[1],
        reverse=True,
    )
    fastest_area, fastest_delta = area_deltas[0]
    top_module = data["datasets"]["core_modules"][0]
    contributor_share = activity["top_10_identity_share"]
    for row in data["datasets"]["release_intervals"]:
        row["median_gap_days"] = releases["median_minor_release_gap_days"]
        row["latest_gap_days"] = releases["latest_minor_release_gap_days"]
        row["stable_release"] = LIVE_GITHUB["latest_release"]
        row["main_version"] = "0.19.0"
    for row in data["datasets"]["contributors"]:
        row["non_bot_author_identities"] = activity["non_bot_author_identities"]
        row["top_10_identity_share"] = activity["top_10_identity_share"]

    local_path = "docs/project-analysis/analysis_data.json"
    notes_path = "docs/project-analysis/SOURCE_NOTES.md"
    source_definitions = [
        {
            "id": "summary_local_sql",
            "label": f"仓库总览指标（main@{summary['lifetime']['head_short']}）",
            "path": local_path,
            "engine": "SQLite over generated Git/filesystem snapshot",
            "sql": "SELECT lifetime_commits, current_commits, prior_commits, commit_growth, tracked_files, megatron_files, test_files, top_module, top_module_files FROM headline_metrics",
            "description": "生成脚本先读取完整 Git 历史和 HEAD 文件清单，再在内存 SQLite 中执行此选择查询；用于本地总览卡片和摘要。",
        },
        {
            "id": "summary_github_sql",
            "label": "GitHub 公开仓库页指标（2026-07-14）",
            "href": "https://github.com/NVIDIA/Megatron-LM",
            "engine": "SQLite over reviewed GitHub HTML snapshot",
            "sql": "SELECT stars, open_pull_requests FROM headline_metrics",
            "description": "Stars 和开放 PR 来自人工复核的公开仓库页，再通过此查询装入报告；动态值按约数阅读。",
        },
        {
            "id": "monthly_commits_sql",
            "label": "月度 Git 提交序列",
            "path": local_path,
            "engine": "SQLite over local Git snapshot",
            "sql": "SELECT month, month_label, commits, period_status FROM monthly_commits ORDER BY month",
            "description": "本地 Git 历史按 committer calendar month 聚合；2026-07 是截至 07-14 的部分月。",
        },
        {
            "id": "area_comparison_sql",
            "label": "两个完整窗口的路径区域触达",
            "path": local_path,
            "engine": "SQLite over local Git snapshot",
            "sql": "SELECT area, period, commits FROM area_comparison",
            "description": "提交路径先按规则映射为多标签区域，再比较两个完整且等长的 12 个月窗口。",
        },
        {
            "id": "core_modules_sql",
            "label": "Megatron Core 模块文件清单",
            "path": local_path,
            "engine": "SQLite over HEAD tracked-file snapshot",
            "sql": "SELECT module, files FROM core_modules ORDER BY files DESC, module ASC",
            "description": "按 megatron/core 下第一级模块统计 HEAD 追踪文件数，并取前 15。",
        },
        {
            "id": "test_assets_sql",
            "label": "测试资产与仓库文件总览",
            "path": local_path,
            "engine": "SQLite over HEAD tracked-file snapshot",
            "sql": "SELECT t.asset, t.count, t.definition, h.test_files, h.megatron_files FROM test_assets AS t CROSS JOIN headline_metrics AS h ORDER BY t.count DESC",
            "description": "路径模式识别测试资产，并与 tests/、megatron/ 文件总量交叉选择；数量不等于覆盖率。",
        },
        {
            "id": "release_intervals_sql",
            "label": "Core minor tag 间隔",
            "href": "https://github.com/NVIDIA/Megatron-LM/releases",
            "engine": "SQLite over local Git tags + GitHub Releases snapshot",
            "sql": "SELECT version, tag_date, days_since_previous_minor, median_gap_days, latest_gap_days, stable_release, main_version FROM release_intervals ORDER BY tag_date",
            "description": "节奏图使用本地非 RC minor tag 的 creatordate；正式最新版本由 GitHub Releases 复核。",
        },
        {
            "id": "contributors_sql",
            "label": "完整 12 个月作者身份分布",
            "path": local_path,
            "engine": "SQLite over local Git snapshot",
            "sql": "SELECT identity, commits, share_of_human_commits, non_bot_author_identities, top_10_identity_share FROM contributors ORDER BY commits DESC LIMIT 8",
            "description": "按 author email 身份聚合并排除明显 bot；不合并别名，不把提交量解释为全部贡献。",
        },
        {
            "id": "footprint_sql",
            "label": "HEAD 顶层目录工程足迹",
            "path": local_path,
            "engine": "SQLite over HEAD tracked-file snapshot",
            "sql": "SELECT area, tracked_files, code_lines, reviewable_text_lines FROM top_level_footprint ORDER BY tracked_files DESC",
            "description": "文件来自 HEAD 追踪清单，物理行从当前 checkout 中对应追踪文件读取。",
        },
        {
            "id": "release_layers_sql",
            "label": "Release、main 与 dev 成熟度边界",
            "href": "https://github.com/NVIDIA/Megatron-LM/releases",
            "engine": "SQLite over release + local version + roadmap snapshot",
            "sql": "SELECT layer, version, as_of, meaning FROM release_layers ORDER BY as_of DESC",
            "description": "正式 release、本地 main 版本和 dev tracker 分层展示，防止把不同承诺等级混为一谈。",
        },
        {
            "id": "roadmap_sql",
            "label": "官方路线图与结构性推断（#4003、#4468、#4815）",
            "path": notes_path,
            "engine": "SQLite over reviewed GitHub issue snapshot",
            "sql": "SELECT theme, current_status, evidence, next_6_12_months, confidence FROM roadmap ORDER BY theme",
            "description": "官方 issue 状态与本地结构性推断分开标注置信度；状态按 2026-07-14 阅读。",
        },
    ]
    sources_manifest = [
        {key: definition[key] for key in ("id", "label", "path", "href") if key in definition}
        for definition in source_definitions
    ]
    source_records = [
        {
            **manifest_source,
            "query": {
                "engine": definition["engine"],
                "sql": definition["sql"],
                "description": definition["description"],
                "executed_at": GENERATED_AT,
                "filters": [
                    "趋势：2023-01-01 至 2026-07-14",
                    "本期：2025-07-01 至 2026-06-30",
                    "上期：2024-07-01 至 2025-06-30",
                ],
                "metric_definitions": [
                    "区域触达为多标签计数，区域总和不等于提交总数。",
                    "作者身份按 author email 去重，别名可能把同一人拆开。",
                    "文件和物理行只描述维护表面积，不代表复杂度、价值或质量。",
                ],
            },
        }
        for definition, manifest_source in zip(source_definitions, sources_manifest)
    ]

    # The portable report reader currently overflows by 8 px when a metric-strip
    # is present in a long report. Headline values stay in the executive summary
    # and source-backed narrative until that renderer issue is fixed.
    cards: list[dict] = []

    charts = [
        {
            "id": "monthly_commits",
            "title": "每月提交数",
            "subtitle": "2023-01 至 2026-07；最后一个点只统计到 7 月 14 日。",
            "type": "line",
            "intent": "trend",
            "question": "项目提交活动在过去三年半如何变化？",
            "rationale": "月度折线保留了季节性和波动，且完整时间序列超过 12 个点；明确标注部分月份，避免把 2026-07 的低值解释为下滑。",
            "comparisonContext": {
                "grain": "calendar month",
                "unit": "commits",
                "baseline": "full local Git history within the plotted range",
            },
            "dataset": "monthly_commits",
            "sourceId": "monthly_commits_sql",
            "valueFormat": "compact",
            "encodings": {
                "x": {"field": "month", "type": "temporal", "label": "月份"},
                "y": {"field": "commits", "type": "quantitative", "label": "提交数"},
                "tooltip": [
                    {"field": "month_label", "type": "text", "label": "月份"},
                    {
                        "field": "commits",
                        "type": "quantitative",
                        "label": "提交数",
                        "format": "number",
                    },
                    {"field": "period_status", "type": "text", "label": "数据状态"},
                ],
            },
        },
        {
            "id": "area_comparison",
            "title": "两个完整 12 个月窗口的区域触达提交数",
            "subtitle": "同一提交可触达多个区域，因此各栏不能相加为总提交数。",
            "type": "horizontalBar",
            "intent": "comparison",
            "question": "项目精力正在向哪些工程区域移动？",
            "rationale": "区域名称较长，横向分组条形图便于逐项比较本期与上期；两种颜色只表达两个等长窗口。",
            "comparisonContext": {
                "grain": "unique commits touching each area within a 12-month window",
                "unit": "commits",
                "baseline": "2024-07-01 through 2025-06-30",
                "denominator": "all commits in each window; areas are multi-label",
            },
            "dataset": "area_comparison",
            "sourceId": "area_comparison_sql",
            "valueFormat": "compact",
            "encodings": {
                "x": {"field": "area", "type": "nominal", "label": "工程区域"},
                "y": {"field": "commits", "type": "quantitative", "label": "触达提交数"},
                "color": {"field": "period", "type": "nominal", "label": "窗口"},
                "tooltip": [
                    {"field": "period", "type": "text", "label": "窗口"},
                    {
                        "field": "commits",
                        "type": "quantitative",
                        "label": "触达提交数",
                        "format": "number",
                    },
                ],
            },
        },
        {
            "id": "core_modules",
            "title": "Megatron Core 模块文件规模（前 15）",
            "subtitle": "按 HEAD 追踪文件数排序；规模表示表面积，不代表价值或复杂度。",
            "type": "horizontalBar",
            "intent": "comparison",
            "question": "Core 当前最大的代码模块表面积在哪里？",
            "rationale": "横向条形图适合比较长模块名和单一规模指标；只展示前 15 项以保持可读性。",
            "comparisonContext": {
                "grain": "tracked file",
                "unit": "files",
                "baseline": f"main@{summary['lifetime']['head_short']}",
            },
            "dataset": "core_modules",
            "sourceId": "core_modules_sql",
            "valueFormat": "number",
            "encodings": {
                "x": {"field": "module", "type": "nominal", "label": "Core 模块"},
                "y": {"field": "files", "type": "quantitative", "label": "追踪文件数"},
                "tooltip": [
                    {
                        "field": "files",
                        "type": "quantitative",
                        "label": "文件数",
                        "format": "number",
                    }
                ],
            },
        },
        {
            "id": "test_assets",
            "title": "测试与自动化资产清单",
            "subtitle": "指标有不同定义且可能重叠，用于观察测试矩阵的工程体量。",
            "type": "horizontalBar",
            "intent": "comparison",
            "question": "项目维护了哪些主要测试资产，它们各有多大？",
            "rationale": "类别较少且名称较长，单序列横向条形图能清晰呈现数量级差异，同时避免把不同资产错误堆叠。",
            "comparisonContext": {
                "grain": "tracked test or workflow artifact",
                "unit": "files",
                "baseline": f"main@{summary['lifetime']['head_short']}",
            },
            "dataset": "test_assets",
            "sourceId": "test_assets_sql",
            "valueFormat": "number",
            "encodings": {
                "x": {"field": "asset", "type": "nominal", "label": "资产类型"},
                "y": {"field": "count", "type": "quantitative", "label": "文件数"},
                "tooltip": [
                    {"field": "count", "type": "quantitative", "label": "数量", "format": "number"},
                    {"field": "definition", "type": "text", "label": "口径"},
                ],
            },
        },
        {
            "id": "release_cadence",
            "title": "Core minor 版本间隔",
            "subtitle": "使用本地非 RC tag 的创建日期；0.13.0 作为首个基线点。",
            "type": "bar",
            "intent": "trend",
            "question": "最近几个 Core minor 版本的发布节奏是否稳定？",
            "rationale": "每个版本与上一 minor 的天数是离散时长，柱状图比日期轴更直接地显示节奏波动。",
            "comparisonContext": {
                "grain": "non-RC minor release tag",
                "unit": "days since previous minor tag",
                "baseline": "core_v0.13.0 tag creatordate",
            },
            "dataset": "release_intervals",
            "sourceId": "release_intervals_sql",
            "valueFormat": "number",
            "encodings": {
                "x": {"field": "version", "type": "ordinal", "label": "Core 版本"},
                "y": {
                    "field": "days_since_previous_minor",
                    "type": "quantitative",
                    "label": "距上一 minor（天）",
                },
                "tooltip": [
                    {"field": "tag_date", "type": "text", "label": "Tag 日期"},
                    {
                        "field": "days_since_previous_minor",
                        "type": "quantitative",
                        "label": "间隔天数",
                        "format": "number",
                    },
                ],
            },
        },
    ]

    tables = [
        {
            "id": "release_layers",
            "title": "版本与成熟度边界",
            "subtitle": "Release、main 与 dev tracker 是三个不同承诺层级。",
            "dataset": "release_layers",
            "sourceId": "release_layers_sql",
            "defaultSort": {"field": "as_of", "direction": "desc"},
            "density": "spacious",
            "columns": [
                {"field": "layer", "label": "层级", "type": "text"},
                {"field": "version", "label": "版本 / 状态", "type": "text"},
                {"field": "as_of", "label": "截至", "type": "date"},
                {"field": "meaning", "label": "应如何理解", "type": "text"},
            ],
        },
        {
            "id": "roadmap",
            "title": "未来 6–12 个月发展雷达",
            "subtitle": "官方路线图事实与结构性推断分开标注置信度。",
            "dataset": "roadmap",
            "sourceId": "roadmap_sql",
            "defaultSort": {"field": "theme", "direction": "asc"},
            "density": "spacious",
            "columns": [
                {"field": "theme", "label": "主题", "type": "text"},
                {"field": "current_status", "label": "当前状态", "type": "text"},
                {"field": "evidence", "label": "证据", "type": "text"},
                {"field": "next_6_12_months", "label": "未来 6–12 个月", "type": "text"},
                {"field": "confidence", "label": "置信度", "type": "text"},
            ],
        },
        {
            "id": "top_level_footprint",
            "title": "顶层目录工程足迹",
            "subtitle": "代码行与可读文本行均为物理行数，只用于理解仓库构成。",
            "dataset": "top_level_footprint",
            "sourceId": "footprint_sql",
            "defaultSort": {"field": "tracked_files", "direction": "desc"},
            "density": "dense",
            "columns": [
                {"field": "area", "label": "顶层区域", "type": "text"},
                {"field": "tracked_files", "label": "追踪文件", "format": "number"},
                {"field": "code_lines", "label": "代码物理行", "format": "compact"},
                {
                    "field": "reviewable_text_lines",
                    "label": "代码/配置/文档物理行",
                    "format": "compact",
                },
            ],
        },
    ]

    blocks = [
        {"id": "report_title", "type": "markdown", "layout": "full", "body": f"# {TITLE}"},
        {
            "id": "executive_summary",
            "type": "markdown",
            "layout": "full",
            "sourceId": "summary_local_sql",
            "body": (
                "## Executive Summary｜执行摘要\n\n"
                f"**结论：Megatron-LM 正从高性能训练代码库演进为覆盖训练、推理、后训练与 RL 的平台型底座；最近一个完整 12 个月仍有 {activity['current_commits']:,} 次提交，较上一等长窗口 {growth_text}。**\n\n"
                "- 速度没有以牺牲工程面为代价：测试/CI 仍是最广泛被触达的区域，大规模 golden、功能配置和单元测试构成了硬件 × 模型 × 并行策略矩阵。\n"
                "- 价值重心正在向 MoE、新模型架构、FSDP/通信重叠、长上下文、推理与 RL 扩张；这是一条平台化路径，而不是单点训练脚本的线性增长。\n"
                "- 最大治理挑战不是缺功能，而是明确 release / main / dev 的成熟度边界、消化高协作吞吐、控制配置与文档漂移，并把测试资产量转化为可见的可靠性指标。"
            ),
        },
        {
            "id": "headline_local_snapshot",
            "type": "markdown",
            "layout": "full",
            "sourceId": "summary_local_sql",
            "body": (
                f"**本地快照：** {summary['lifetime']['lifetime_commits']:,} 次历史提交 · "
                f"{inventory['tracked_files']:,} 个追踪文件 · {inventory['test_files']:,} 个 `tests/` 文件 · "
                f"最近完整 12 个月 {activity['current_commits']:,} 次提交（{growth_text}）。"
            ),
        },
        {
            "id": "headline_live_snapshot",
            "type": "markdown",
            "layout": "full",
            "sourceId": "summary_github_sql",
            "body": (
                f"**公开页面快照（2026-07-14）：** 约 {LIVE_GITHUB['stars'] / 1000:.1f}k Stars · "
                f"约 {LIVE_GITHUB['open_pull_requests']} 个开放 PR。"
            ),
        },
        {
            "id": "status_heading",
            "type": "markdown",
            "layout": "full",
            "body": "## 1. 现状：规模已经是平台级，而非单一训练实现",
        },
        {
            "id": "status_narrative",
            "type": "markdown",
            "layout": "full",
            "sourceId": "summary_local_sql",
            "body": (
                f"HEAD 追踪了 **{inventory['tracked_files']:,} 个文件**，其中 `tests/` 有 **{inventory['test_files']:,} 个**，"
                f"`megatron/` 有 **{inventory['megatron_files']:,} 个**。Core 最大模块是 **{top_module['module']}**（{top_module['files']} 个文件），"
                "推理、模型、Transformer、重分片、分布式检查点等模块共同说明项目边界已经越过“训练循环”。"
            ),
        },
        {"id": "core_modules_block", "type": "chart", "layout": "full", "chartId": "core_modules"},
        {
            "id": "core_modules_insight",
            "type": "markdown",
            "layout": "full",
            "sourceId": "core_modules_sql",
            "body": (
                "**解读：** 文件规模最大的区域不是一个孤立模型，而是一组可组合基础设施。"
                "`inference`、`models`、`transformer` 与 `resharding` 同时进入前列，意味着训练产物向在线推理、弹性形态转换和多架构复用延伸。"
                "文件数只表示维护表面积，不能替代复杂度、调用量或性能价值测量。"
            ),
        },
        {
            "id": "top_level_table",
            "type": "table",
            "layout": "full",
            "tableId": "top_level_footprint",
        },
        {
            "id": "momentum_heading",
            "type": "markdown",
            "layout": "full",
            "body": "## 2. 趋势：高位波动中的持续演进",
        },
        {
            "id": "monthly_commits_block",
            "type": "chart",
            "layout": "full",
            "chartId": "monthly_commits",
        },
        {
            "id": "monthly_commits_insight",
            "type": "markdown",
            "layout": "full",
            "sourceId": "monthly_commits_sql",
            "body": (
                f"**解读：** 最近完整 12 个月共 {activity['current_commits']:,} 次提交，上一窗口为 {activity['prior_commits']:,} 次（{growth_text}）。"
                "月度波动明显，更适合按季度或完整滚动窗口判断动量；2026-07 只含 14 天，不能作为趋势拐点。"
            ),
        },
        {
            "id": "area_comparison_block",
            "type": "chart",
            "layout": "full",
            "chartId": "area_comparison",
        },
        {
            "id": "area_comparison_insight",
            "type": "markdown",
            "layout": "full",
            "sourceId": "area_comparison_sql",
            "body": (
                f"**解读：** 按多标签触达口径，增量最大的区域是 **{fastest_area}**（比上一窗口多 {fastest_delta:+,} 个触达提交）。"
                "测试与 CI 的高触达量反映兼容矩阵与持续集成的维护成本；Transformer/模型、分布式/优化器以及推理/RL 的并行演进，说明项目同时在扩能力边界和重做底层抽象。"
            ),
        },
        {
            "id": "quality_heading",
            "type": "markdown",
            "layout": "full",
            "body": "## 3. 质量工程：资产密度很高，下一步要看有效性",
        },
        {"id": "test_assets_block", "type": "chart", "layout": "full", "chartId": "test_assets"},
        {
            "id": "test_assets_insight",
            "type": "markdown",
            "layout": "full",
            "sourceId": "test_assets_sql",
            "body": (
                f"**解读：** `tests/` 追踪文件数约为 `megatron/` 的 **{test_to_product:.1f} 倍**。"
                "905 份 golden JSON 和 326 份功能测试模型配置，体现了模型、GPU、并行策略、恢复与数值收敛的组合复杂度。"
                "但文件数不能回答覆盖率、失败逃逸率、flake、CI 等待时间或 golden 变更是否合理；这些是下一阶段应补齐的经营指标。"
            ),
        },
        {
            "id": "release_heading",
            "type": "markdown",
            "layout": "full",
            "body": "## 4. 发布与边界：快节奏要求更强的成熟度标识",
        },
        {
            "id": "release_cadence_block",
            "type": "chart",
            "layout": "full",
            "chartId": "release_cadence",
        },
        {
            "id": "release_cadence_insight",
            "type": "markdown",
            "layout": "full",
            "sourceId": "release_intervals_sql",
            "body": (
                f"**解读：** 0.13.0–0.18.0 的非 RC minor tag 中，相邻版本间隔中位数为 **{releases['median_minor_release_gap_days']} 天**，"
                f"最近一次间隔为 **{releases['latest_minor_release_gap_days']} 天**。正式 release 已到 0.18.0，而本地 main 声明 0.19.0；"
                "快速节奏使“代码存在”“main 可用”“dev ready”“正式支持”必须分别表达。"
            ),
        },
        {
            "id": "release_layers_block",
            "type": "table",
            "layout": "full",
            "tableId": "release_layers",
        },
        {
            "id": "collaboration_heading",
            "type": "markdown",
            "layout": "full",
            "body": "## 5. 协作现状：高吞吐与集中度并存",
        },
        {
            "id": "contributors_insight",
            "type": "markdown",
            "layout": "full",
            "sourceId": "contributors_sql",
            "body": (
                f"**解读：** 最近完整窗口识别到 {activity['non_bot_author_identities']} 个非 bot 作者 email 身份，前 10 个身份贡献约 **{contributor_share:.1%}** 的非 bot 提交。"
                "这说明核心维护能力仍有集中度。身份别名会高估人数，提交量也不等于评审、设计和社区支持贡献，因此这项统计只应用于资源风险提示。"
            ),
        },
        {
            "id": "collaboration_live_snapshot",
            "type": "markdown",
            "layout": "full",
            "sourceId": "summary_github_sql",
            "body": (
                "**公开协作面：** 2026-07-14 仓库页约有 **640 个开放 PR**。"
                "这个值同时表示社区吞吐机会和评审/合并治理压力，不能脱离 PR 年龄、阻塞原因与关闭率单独判断健康度。"
            ),
        },
        {
            "id": "roadmap_heading",
            "type": "markdown",
            "layout": "full",
            "body": "## 6. 发展判断：未来 6–12 个月的五条主线",
        },
        {"id": "roadmap_block", "type": "table", "layout": "full", "tableId": "roadmap"},
        {
            "id": "roadmap_narrative",
            "type": "markdown",
            "layout": "full",
            "sourceId": "roadmap_sql",
            "body": (
                "**综合判断：** 近期竞争力将由三层共同决定：上层快速接入前沿模型与后训练范式，中层把训练/推理/重分片串成稳定生命周期，"
                "底层继续以 FSDP、通信重叠、长上下文和 Blackwell 优化提升单位 GPU 产出。"
                "官方 tracker 支持前两层的方向判断；关于支持等级和治理方式的结论属于基于仓库结构的推断。"
            ),
        },
        {
            "id": "recommendations",
            "type": "markdown",
            "layout": "full",
            "body": (
                "## 7. 建议：把高速开发转化为可预测的平台能力\n\n"
                "1. **建立能力成熟度矩阵。** 对每项能力统一标记 `experimental / dev-ready / main-supported / released`，并同时列出硬件、模型、精度和并行组合。\n"
                "2. **把测试资产升级为质量经营指标。** 持续公布 flake 率、首轮通过率、CI 等待/运行时长、重跑率、golden churn 与失败逃逸率。\n"
                "3. **继续推进显式配置和进程组依赖。** 减少全局状态，让 Core 更容易嵌入推理、RL、Bridge 和外部训练循环。\n"
                "4. **定义推理与 RL 的支持边界。** 明确哪些 API 是产品级承诺，哪些仍是参考实现，避免平台表面积扩张后产生错误稳定性预期。\n"
                "5. **自动检查文档与代码漂移。** 将 Python 版本、extras、版本号、入口脚本和支持矩阵纳入 CI 一致性校验。\n"
                "6. **管理协作吞吐而非只看 PR 数。** 对开放 PR 按等待时间、评审阻塞、替代实现和路线图归属分层，降低高并发下的重复劳动。"
            ),
        },
        {
            "id": "questions",
            "type": "markdown",
            "layout": "full",
            "body": (
                "## 8. 建议继续追问的问题\n\n"
                "- 哪些测试失败最消耗 GPU 小时，哪些组合已经没有新增缺陷收益？\n"
                "- 从 PR 首次提交到合并，等待主要发生在 CI、CODEOWNERS 评审还是方案收敛？\n"
                "- release 与 main 在真实用户工作负载上的性能/数值差异有多大？\n"
                "- 推理、RL、MIMO、重分片各自的外部采用率和支持工单量是多少？\n"
                "- 进程组显式化与配置统一完成后，能删除多少兼容路径和重复参数？"
            ),
        },
        {
            "id": "caveats",
            "type": "markdown",
            "layout": "full",
            "body": (
                "## 9. 口径、边界与置信度\n\n"
                "- **可高置信复现：** 本地 Git 提交、文件、tag 与路径触达统计，固定在报告中的 HEAD 和时间窗口。\n"
                "- **需带时间戳阅读：** GitHub stars、forks、开放 Issue/PR 会持续变化；本报告是 2026-07-14 公开页面快照。\n"
                "- **不等价关系：** 提交数不等于产出价值；文件数不等于复杂度；测试资产数不等于覆盖率；开放 PR 数不等于健康或不健康。\n"
                "- **身份限制：** 作者按 email 身份去重，别名、代提交和 squash 会改变分布。\n"
                "- **预测边界：** 未来判断是基于官方路线图和仓库结构的有依据推断，不是发布日期或功能承诺。\n\n"
                "**整体分享建议：可分享，但应保留上述限定。**"
            ),
        },
    ]

    headline_metrics = {
        "lifetime_commits": summary["lifetime"]["lifetime_commits"],
        "current_commits": activity["current_commits"],
        "prior_commits": activity["prior_commits"],
        "commit_growth": activity["commit_growth"],
        "tracked_files": inventory["tracked_files"],
        "megatron_files": inventory["megatron_files"],
        "test_files": inventory["test_files"],
        "top_module": top_module["module"],
        "top_module_files": top_module["files"],
        "stars": LIVE_GITHUB["stars"],
        "open_pull_requests": LIVE_GITHUB["open_pull_requests"],
    }

    datasets = dict(data["datasets"])
    datasets["headline_metrics"] = [headline_metrics]
    return {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": TITLE,
            "description": f"基于 main@{summary['lifetime']['head_short']}、完整 Git 历史与 2026-07-14 官方公开页面快照的项目深度体检。",
            "generatedAt": GENERATED_AT,
            "cards": cards,
            "charts": charts,
            "tables": tables,
            "sources": sources_manifest,
            "blocks": blocks,
        },
        "snapshot": {
            "version": 1,
            "generatedAt": GENERATED_AT,
            "status": "ready",
            "datasets": datasets,
            "accessIssues": [],
        },
        "sources": source_records,
        "package_info": {
            "originUrl": "artifact://megatron-lm-project-analysis",
            "controls": {"edit": False, "refresh": False},
        },
    }


def build_notebook(data: dict) -> dict:
    """Create a lightweight, dependency-free notebook companion.

    The notebook reads the reviewed JSON snapshot; the generator remains the
    authoritative executable pipeline because the repository host does not
    provide nbformat/nbclient.
    """

    activity = data["summary"]["activity"]
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Megatron-LM 项目体检：可复现分析附录\n",
                    "\n",
                    "权威计算入口是 `generate_analysis.py`；本 notebook 用于交互检查已审阅的 `analysis_data.json`。\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import json\n",
                    "\n",
                    "data = json.loads(Path('analysis_data.json').read_text(encoding='utf-8'))\n",
                    "data['summary']\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "monthly = data['datasets']['monthly_commits']\n",
                    "complete_months = [row for row in monthly if row['period_status'] == '完整月']\n",
                    "sorted(complete_months, key=lambda row: row['commits'], reverse=True)[:10]\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "activity = data['summary']['activity']\n",
                    f"assert activity['current_commits'] == {activity['current_commits']}\n",
                    f"assert activity['prior_commits'] == {activity['prior_commits']}\n",
                    "activity\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate_source_queries(artifact: dict) -> None:
    """Execute every published SQL query against the bounded report snapshot."""

    connection = sqlite3.connect(":memory:")
    try:
        for table_name, rows in artifact["snapshot"]["datasets"].items():
            if not rows:
                continue
            columns = list(dict.fromkeys(key for row in rows for key in row))
            declarations: list[str] = []
            for column in columns:
                values = [row.get(column) for row in rows if row.get(column) is not None]
                if values and all(isinstance(value, (bool, int)) for value in values):
                    sql_type = "INTEGER"
                elif values and all(isinstance(value, (bool, int, float)) for value in values):
                    sql_type = "REAL"
                else:
                    sql_type = "TEXT"
                declarations.append(f'"{column}" {sql_type}')
            connection.execute(f'CREATE TABLE "{table_name}" ({", ".join(declarations)})')
            placeholders = ", ".join("?" for _ in columns)
            column_sql = ", ".join(f'"{column}"' for column in columns)
            connection.executemany(
                f'INSERT INTO "{table_name}" ({column_sql}) VALUES ({placeholders})',
                [[row.get(column) for column in columns] for row in rows],
            )

        for source in artifact["sources"]:
            sql = source.get("query", {}).get("sql")
            assert isinstance(sql, str) and sql.lstrip().upper().startswith(
                ("SELECT", "WITH")
            ), source.get("id")
            rows = connection.execute(sql).fetchall()
            assert rows, f"Source query returned no rows: {source.get('id')}"
    finally:
        connection.close()


def validate(data: dict, artifact: dict) -> None:
    datasets = data["datasets"]
    summary = data["summary"]
    assert summary["lifetime"]["lifetime_commits"] == 9214
    assert summary["lifetime"]["head"] == "48a887fecd01674346f724dcf44f417f455989f0"
    assert len(datasets["monthly_commits"]) >= 42
    assert datasets["monthly_commits"][-1]["period_status"] == "月内截至 07-14"
    assert summary["activity"]["current_commits"] > 0
    assert summary["activity"]["prior_commits"] > 0
    assert summary["inventory"]["test_files"] > summary["inventory"]["megatron_files"]
    assert len(datasets["core_modules"]) == 15
    assert len(datasets["contributors"]) == 8
    assert all(row["count"] > 0 for row in datasets["test_assets"])
    assert artifact["manifest"]["title"] == TITLE
    assert artifact["manifest"]["blocks"][0]["body"] == f"# {TITLE}"
    assert artifact["manifest"]["blocks"][1]["body"].startswith("## Executive Summary")
    source_ids = {source["id"] for source in artifact["manifest"]["sources"]}
    for collection in ("cards", "charts", "tables"):
        for item in artifact["manifest"][collection]:
            assert item["sourceId"] in source_ids, (collection, item["id"])
    for chart in artifact["manifest"]["charts"]:
        assert chart["intent"] and chart["question"] and len(chart["rationale"]) >= 24
        assert chart["dataset"] in artifact["snapshot"]["datasets"]
    validate_source_queries(artifact)


def main() -> None:
    files = tracked_files()
    top_level, modules, test_data = file_inventory(files)
    commit_records = parse_commits_with_paths()
    area_rows, contributor_rows, activity_summary = window_analysis(commit_records)
    cadence_rows, cadence_summary = release_cadence()
    lifetime = lifetime_summary()

    data = {
        "metadata": {
            "title": TITLE,
            "generated_at": GENERATED_AT,
            "snapshot_date": SNAPSHOT_DATE.isoformat(),
            "repository": "NVIDIA/Megatron-LM",
            "head": lifetime["head"],
            "methodology": "docs/project-analysis/SOURCE_NOTES.md",
        },
        "summary": {
            "lifetime": lifetime,
            "inventory": test_data["summary"],
            "activity": activity_summary,
            "releases": cadence_summary,
            "github_live": LIVE_GITHUB,
        },
        "datasets": {
            "monthly_commits": monthly_activity(),
            "area_comparison": area_rows,
            "core_modules": modules,
            "test_assets": test_data["assets"],
            "release_intervals": [
                row for row in cadence_rows if row["days_since_previous_minor"] is not None
            ],
            "contributors": contributor_rows,
            "top_level_footprint": top_level,
            "release_layers": release_layer_rows(lifetime["head_short"]),
            "roadmap": roadmap_rows(),
        },
    }
    artifact = build_artifact(data)
    validate(data, artifact)
    write_json(OUT / "analysis_data.json", data)
    write_json(OUT / "artifact.json", artifact)
    write_json(OUT / "megatron_lm_analysis.ipynb", build_notebook(data))

    compact = {
        "head": lifetime["head_short"],
        "lifetime_commits": lifetime["lifetime_commits"],
        "current_commits": activity_summary["current_commits"],
        "prior_commits": activity_summary["prior_commits"],
        "commit_growth": activity_summary["commit_growth"],
        "tracked_files": test_data["summary"]["tracked_files"],
        "test_files": test_data["summary"]["test_files"],
        "megatron_files": test_data["summary"]["megatron_files"],
        "median_release_gap_days": cadence_summary["median_minor_release_gap_days"],
        "output": str(OUT.relative_to(ROOT)),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
