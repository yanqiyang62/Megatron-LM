#!/usr/bin/env python3
"""Inspect and expand the logical data-center topology for the 340B recipe.

The simulator is intentionally dependency-free. It validates the placement,
shows Megatron communication groups, estimates ideal link-transfer lower bounds,
and can expand the parametric JSON into explicit components and links.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TOPOLOGY = Path(__file__).with_name("340b_datacenter_topology.json")


@dataclass(frozen=True)
class RankCoordinates:
    """Megatron logical coordinates and their physical placement."""

    rank: int
    tp: int
    dp: int
    pp: int

    @property
    def rack(self) -> int:
        return self.pp

    @property
    def node(self) -> int:
        return self.dp

    @property
    def gpu(self) -> int:
        return self.tp

    @property
    def physical_id(self) -> str:
        return f"rack-{self.rack:02d}/node-{self.node:02d}/gpu-{self.gpu:02d}"


def load_topology(path: Path) -> dict[str, Any]:
    """Load a topology JSON file and validate its internal dimensions."""

    with path.open(encoding="utf-8") as stream:
        topology = json.load(stream)
    validate_schema(topology)
    return topology


def validate_schema(topology: dict[str, Any]) -> None:
    """Validate that physical and logical topology dimensions agree."""

    cluster = topology["cluster"]
    parallel = topology["parallelism"]
    expected_nodes = cluster["racks"] * cluster["nodes_per_rack"]
    expected_gpus = expected_nodes * cluster["gpus_per_node"]
    parallel_world = (
        parallel["tensor_parallel"]
        * parallel["pipeline_parallel"]
        * parallel["data_parallel"]
        * parallel["context_parallel"]
    )
    errors = []
    if cluster["nodes"] != expected_nodes:
        errors.append(f"cluster.nodes={cluster['nodes']} but rack product={expected_nodes}")
    if cluster["gpus"] != expected_gpus:
        errors.append(f"cluster.gpus={cluster['gpus']} but node product={expected_gpus}")
    if parallel["world_size"] != parallel_world:
        errors.append(
            f"parallel.world_size={parallel['world_size']} but parallel product={parallel_world}"
        )
    if expected_gpus != parallel_world:
        errors.append(f"physical GPUs={expected_gpus} but parallel ranks={parallel_world}")
    if parallel["tensor_parallel"] != cluster["gpus_per_node"]:
        errors.append("tensor-parallel size must match GPUs per node for this placement")
    if parallel["pipeline_parallel"] != cluster["racks"]:
        errors.append("pipeline-parallel size must match rack count for this placement")
    if parallel["data_parallel"] != cluster["nodes_per_rack"]:
        errors.append("data-parallel size must match nodes per rack for this placement")
    if errors:
        raise ValueError("Invalid topology:\n- " + "\n- ".join(errors))


def dims(topology: dict[str, Any]) -> tuple[int, int, int]:
    """Return tensor-, data-, and pipeline-parallel sizes."""

    parallel = topology["parallelism"]
    return (parallel["tensor_parallel"], parallel["data_parallel"], parallel["pipeline_parallel"])


def coordinates_for_rank(topology: dict[str, Any], rank: int) -> RankCoordinates:
    """Convert a global rank to TP, DP, and PP coordinates."""

    tp_size, dp_size, pp_size = dims(topology)
    world_size = tp_size * dp_size * pp_size
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size - 1}]")
    tp = rank % tp_size
    quotient = rank // tp_size
    dp = quotient % dp_size
    pp = quotient // dp_size
    return RankCoordinates(rank=rank, tp=tp, dp=dp, pp=pp)


def rank_for_coordinates(topology: dict[str, Any], *, tp: int, dp: int, pp: int) -> int:
    """Convert TP, DP, and PP coordinates to a global rank."""

    tp_size, dp_size, pp_size = dims(topology)
    if not (0 <= tp < tp_size and 0 <= dp < dp_size and 0 <= pp < pp_size):
        raise ValueError(
            f"coordinates outside tp=[0,{tp_size}), dp=[0,{dp_size}), pp=[0,{pp_size})"
        )
    return tp + tp_size * (dp + dp_size * pp)


def communication_groups(
    topology: dict[str, Any], coordinates: RankCoordinates
) -> dict[str, list[int]]:
    """Return the TP, DP, and PP groups containing one rank."""

    tp_size, dp_size, pp_size = dims(topology)
    return {
        "tp": [
            rank_for_coordinates(topology, tp=tp, dp=coordinates.dp, pp=coordinates.pp)
            for tp in range(tp_size)
        ],
        "dp": [
            rank_for_coordinates(topology, tp=coordinates.tp, dp=dp, pp=coordinates.pp)
            for dp in range(dp_size)
        ],
        "pp": [
            rank_for_coordinates(topology, tp=coordinates.tp, dp=coordinates.dp, pp=pp)
            for pp in range(pp_size)
        ],
    }


def link_by_id(topology: dict[str, Any], link_id: str) -> dict[str, Any]:
    """Look up a parametric link template by identifier."""

    links = topology["fabric"]["link_templates"]
    return next(link for link in links if link["id"] == link_id)


def route_between(
    topology: dict[str, Any], source_rank: int, destination_rank: int
) -> dict[str, Any]:
    """Construct the ideal physical route between two ranks."""

    source = coordinates_for_rank(topology, source_rank)
    destination = coordinates_for_rank(topology, destination_rank)
    if source.rank == destination.rank:
        return {
            "source": source,
            "destination": destination,
            "scope": "same_gpu",
            "rail": source.tp,
            "hops": [],
            "bottleneck_gbps": math.inf,
            "latency_us": 0.0,
        }

    if source.rack == destination.rack and source.node == destination.node:
        link = link_by_id(topology, "gpu-to-nvswitch")
        hops = [
            f"gpu-{source.gpu:02d}",
            f"nvswitch-r{source.rack:02d}n{source.node:02d}",
            f"gpu-{destination.gpu:02d}",
        ]
        traversals = 2
        scope = "within_node"
        bottleneck = link["bandwidth_gbps"]
        latency = traversals * link["latency_us"]
    elif source.rack == destination.rack:
        link = link_by_id(topology, "node-to-leaf")
        rail = source.tp
        hops = [
            f"node-r{source.rack:02d}n{source.node:02d}.nic{rail}",
            f"leaf-r{source.rack:02d}-rail{rail}",
            f"node-r{destination.rack:02d}n{destination.node:02d}.nic{rail}",
        ]
        traversals = 2
        scope = "within_rack"
        bottleneck = link["bandwidth_gbps"]
        latency = traversals * link["latency_us"]
    else:
        node_link = link_by_id(topology, "node-to-leaf")
        spine_link = link_by_id(topology, "leaf-to-spine-bundle")
        rail = source.tp
        hops = [
            f"node-r{source.rack:02d}n{source.node:02d}.nic{rail}",
            f"leaf-r{source.rack:02d}-rail{rail}",
            f"spine-rail{rail}",
            f"leaf-r{destination.rack:02d}-rail{rail}",
            f"node-r{destination.rack:02d}n{destination.node:02d}.nic{rail}",
        ]
        scope = "cross_rack"
        bottleneck = min(node_link["bandwidth_gbps"], spine_link["bandwidth_gbps"])
        latency = 2 * node_link["latency_us"] + 2 * spine_link["latency_us"]

    return {
        "source": source,
        "destination": destination,
        "scope": scope,
        "rail": source.tp,
        "hops": hops,
        "bottleneck_gbps": bottleneck,
        "latency_us": latency,
    }


def transfer_time_ms(route: dict[str, Any], message_mib: float, factor: float = 1.0) -> float:
    """Estimate an ideal serialization-plus-link-latency lower bound."""

    if math.isinf(route["bottleneck_gbps"]):
        return 0.0
    payload_bits = message_mib * 1024 * 1024 * 8 * factor
    serialization_seconds = payload_bits / (route["bottleneck_gbps"] * 1_000_000_000)
    return serialization_seconds * 1000 + route["latency_us"] / 1000


def print_summary(topology: dict[str, Any], message_mib: float) -> None:
    """Print cluster placement and representative communication costs."""

    model = topology["model"]
    cluster = topology["cluster"]
    parallel = topology["parallelism"]
    print(
        f"{topology['name']}: {model['estimated_parameters'] / 1e9:.2f}B parameters, "
        f"{cluster['gpus']} GPUs, {cluster['nodes']} nodes, {cluster['racks']} racks"
    )
    print(
        "parallelism: "
        f"TP={parallel['tensor_parallel']} x PP={parallel['pipeline_parallel']} x "
        f"DP={parallel['data_parallel']} x CP={parallel['context_parallel']} "
        f"= {parallel['world_size']} ranks"
    )
    print("placement: rack=PP, node-within-rack=DP, GPU-within-node=TP")
    print(f"idealized communication lower bounds for {message_mib:g} MiB per rank:")

    samples = {
        "TP all-reduce": (0, 1, 2 * 7 / 8),
        "DP reduce-scatter + all-gather": (0, 8, 2 * 7 / 8),
        "PP point-to-point": (0, 64, 1.0),
    }
    for label, (source, destination, factor) in samples.items():
        route = route_between(topology, source, destination)
        time_ms = transfer_time_ms(route, message_mib, factor=factor)
        print(
            f"  {label:<34} {route['scope']:<12} "
            f"{route['bottleneck_gbps']:>4g} Gb/s  >= {time_ms:8.3f} ms"
        )


def print_rank(topology: dict[str, Any], rank: int) -> None:
    """Print one rank's physical location and communication groups."""

    coordinates = coordinates_for_rank(topology, rank)
    groups = communication_groups(topology, coordinates)
    print(
        f"rank {rank}: tp={coordinates.tp}, dp={coordinates.dp}, pp={coordinates.pp} "
        f"-> {coordinates.physical_id}"
    )
    for group_name, ranks in groups.items():
        print(f"{group_name.upper()} group: {ranks}")


def print_route(
    topology: dict[str, Any], source: int, destination: int, message_mib: float
) -> None:
    """Print an ideal route and transfer-time estimate."""

    route = route_between(topology, source, destination)
    print(f"{route['source'].physical_id} -> {route['destination'].physical_id}")
    print(f"scope: {route['scope']}; rail: {route['rail']}")
    print("path: " + " -> ".join(route["hops"]))
    print(f"bottleneck: {route['bottleneck_gbps']:g} Gb/s")
    print(
        f"ideal one-way time for {message_mib:g} MiB: {transfer_time_ms(route, message_mib):.3f} ms"
    )


def expanded_topology(topology: dict[str, Any]) -> dict[str, Any]:
    """Expand topology templates into explicit components and links."""

    cluster = topology["cluster"]
    components: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    gpu_link = link_by_id(topology, "gpu-to-nvswitch")
    node_link = link_by_id(topology, "node-to-leaf")
    spine_link = link_by_id(topology, "leaf-to-spine-bundle")

    for rail in range(topology["fabric"]["rails"]):
        components.append({"id": f"spine-rail{rail}", "type": "spine", "rail": rail})

    for rack in range(cluster["racks"]):
        for rail in range(topology["fabric"]["rails"]):
            leaf_id = f"leaf-r{rack:02d}-rail{rail}"
            spine_id = f"spine-rail{rail}"
            components.append({"id": leaf_id, "type": "leaf", "rack": rack, "rail": rail})
            links.append(
                {
                    "source": leaf_id,
                    "destination": spine_id,
                    "class": spine_link["id"],
                    "bandwidth_gbps": spine_link["bandwidth_gbps"],
                    "latency_us": spine_link["latency_us"],
                }
            )

        for node in range(cluster["nodes_per_rack"]):
            node_id = f"node-r{rack:02d}n{node:02d}"
            switch_id = f"nvswitch-r{rack:02d}n{node:02d}"
            components.extend(
                [
                    {"id": node_id, "type": "compute_node", "rack": rack, "node": node},
                    {"id": switch_id, "type": "nvswitch", "rack": rack, "node": node},
                ]
            )
            for gpu in range(cluster["gpus_per_node"]):
                gpu_id = f"gpu-r{rack:02d}n{node:02d}g{gpu:02d}"
                rank = rank_for_coordinates(topology, tp=gpu, dp=node, pp=rack)
                components.append(
                    {
                        "id": gpu_id,
                        "type": "gpu",
                        "rank": rank,
                        "rack": rack,
                        "node": node,
                        "gpu": gpu,
                    }
                )
                links.append(
                    {
                        "source": gpu_id,
                        "destination": switch_id,
                        "class": gpu_link["id"],
                        "bandwidth_gbps": gpu_link["bandwidth_gbps"],
                        "latency_us": gpu_link["latency_us"],
                    }
                )
            for rail in range(topology["fabric"]["rails"]):
                links.append(
                    {
                        "source": f"{node_id}.nic{rail}",
                        "destination": f"leaf-r{rack:02d}-rail{rail}",
                        "class": node_link["id"],
                        "bandwidth_gbps": node_link["bandwidth_gbps"],
                        "latency_us": node_link["latency_us"],
                    }
                )

    return {
        "schema_version": topology["schema_version"],
        "source": topology["name"],
        "components": components,
        "links": links,
    }


def write_expanded(topology: dict[str, Any], output: Path) -> None:
    """Write an explicit topology graph as JSON."""

    expanded = expanded_topology(topology)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(expanded, stream, indent=2)
        stream.write("\n")
    print(
        f"wrote {len(expanded['components'])} components and "
        f"{len(expanded['links'])} links to {output}"
    )


def validate_runtime(
    topology: dict[str, Any], world_size: int, nodes: int, gpus_per_node: int
) -> None:
    """Validate a concrete SLURM allocation against the topology."""

    expected = topology["cluster"]
    mismatches = []
    if world_size != expected["gpus"]:
        mismatches.append(f"world-size {world_size} != {expected['gpus']}")
    if nodes != expected["nodes"]:
        mismatches.append(f"nodes {nodes} != {expected['nodes']}")
    if gpus_per_node != expected["gpus_per_node"]:
        mismatches.append(f"gpus-per-node {gpus_per_node} != {expected['gpus_per_node']}")
    if mismatches:
        raise ValueError("Runtime does not match topology: " + "; ".join(mismatches))
    print(f"topology valid: {nodes} nodes x {gpus_per_node} GPUs = {world_size} ranks")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topology", type=Path, default=DEFAULT_TOPOLOGY, help="topology JSON path"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary = subparsers.add_parser("summary", help="summarize placement and ideal traffic")
    summary.add_argument("--message-mib", type=float, default=256.0)

    rank = subparsers.add_parser("rank", help="show one rank's placement and groups")
    rank.add_argument("rank", type=int)

    route = subparsers.add_parser("route", help="show an ideal route between two ranks")
    route.add_argument("source", type=int)
    route.add_argument("destination", type=int)
    route.add_argument("--message-mib", type=float, default=256.0)

    expand = subparsers.add_parser("expand", help="write explicit components and links")
    expand.add_argument("output", type=Path)

    validate = subparsers.add_parser("validate", help="validate a SLURM allocation")
    validate.add_argument("--world-size", type=int, required=True)
    validate.add_argument("--nodes", type=int, required=True)
    validate.add_argument("--gpus-per-node", type=int, required=True)
    return parser


def main() -> None:
    """Run the topology simulator CLI."""

    args = build_parser().parse_args()
    topology = load_topology(args.topology)
    if args.command == "summary":
        print_summary(topology, args.message_mib)
    elif args.command == "rank":
        print_rank(topology, args.rank)
    elif args.command == "route":
        print_route(topology, args.source, args.destination, args.message_mib)
    elif args.command == "expand":
        write_expanded(topology, args.output)
    elif args.command == "validate":
        validate_runtime(topology, args.world_size, args.nodes, args.gpus_per_node)


if __name__ == "__main__":
    main()
