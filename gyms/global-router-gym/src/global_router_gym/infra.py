# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Infrastructure adapters for live Global Router Gym runs (existing, local, AWS CDK)."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from global_router_gym.schema import (
    AwsCdkConfig,
    ExecutionTarget,
    FixedEndpointRouting,
    ScenarioSpec,
    WeightedEndpointRouting,
)


@dataclass
class ResolvedEnvironment:
    """Live runtime endpoints and optional AWS bastion/cluster handles resolved by an adapter."""

    provider: str
    # Logical endpoint name -> base URL (e.g. {"global": "http://..."})
    endpoints: dict[str, str] = field(default_factory=dict)
    # Region -> regional Global Frontend URL (used by nearest_ingress routing)
    regional_endpoints: dict[str, str] = field(default_factory=dict)
    # Region -> Prometheus /metrics URLs for Global Frontend scraping
    metrics_urls: dict[str, str] = field(default_factory=dict)
    # Region -> EC2 bastion instance ID (when executing via aws_ssm)
    bastion_instances: dict[str, str] = field(default_factory=dict)
    # Region -> discovered pool metadata from CloudFormation / runtime
    discovered_pools: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_endpoint_url(
        self, spec: ScenarioSpec, endpoint_name: str, client_region: str
    ) -> str:
        """Resolve the concrete HTTP base URL for a (endpoint, client_region) pair."""
        ep_spec = spec.global_router.endpoints[endpoint_name]
        if ep_spec.routing == "nearest_ingress":
            if client_region in self.regional_endpoints:
                return self.regional_endpoints[client_region]
        elif isinstance(ep_spec.routing, FixedEndpointRouting):
            ingress_region = next(
                (
                    ing.region
                    for ing in spec.global_router.ingresses
                    if ing.id == ep_spec.routing.fixed
                ),
                client_region,
            )
            if ingress_region in self.regional_endpoints:
                return self.regional_endpoints[ingress_region]
        elif isinstance(ep_spec.routing, WeightedEndpointRouting):
            first_ing = next(iter(ep_spec.routing.weighted))
            ingress_region = next(
                (
                    ing.region
                    for ing in spec.global_router.ingresses
                    if ing.id == first_ing
                ),
                client_region,
            )
            if ingress_region in self.regional_endpoints:
                return self.regional_endpoints[ingress_region]

        if endpoint_name in self.endpoints:
            return self.endpoints[endpoint_name]
        if client_region in self.regional_endpoints:
            return self.regional_endpoints[client_region]
        if self.regional_endpoints:
            return next(iter(self.regional_endpoints.values()))
        raise RuntimeError(
            f"No live URL resolved for endpoint={endpoint_name!r}, region={client_region!r}"
        )


class InfrastructureAdapter(Protocol):
    def prepare(self, spec: ScenarioSpec) -> ResolvedEnvironment:
        ...

    def teardown(self) -> None:
        ...


class ExistingInfraAdapter:
    """Attaches to already-running Global Frontend endpoints without mutating infrastructure."""

    def __init__(self, target: ExecutionTarget) -> None:
        assert target.live is not None
        self._infra = target.live.infrastructure

    def prepare(self, spec: ScenarioSpec) -> ResolvedEnvironment:
        metrics_urls = dict(self._infra.metrics_urls)
        for region, url in self._infra.regional_endpoints.items():
            metrics_urls.setdefault(region, url.rstrip("/") + "/metrics")
        if not metrics_urls:
            for ep_name, url in self._infra.endpoints.items():
                metrics_urls[ep_name] = url.rstrip("/") + "/metrics"
        return ResolvedEnvironment(
            provider="existing",
            endpoints=dict(self._infra.endpoints),
            regional_endpoints=dict(self._infra.regional_endpoints),
            metrics_urls=metrics_urls,
        )

    def teardown(self) -> None:
        return None


class LocalProcessesInfraAdapter:
    """Launches local dynamo-global-frontend process(es) pointing at configured/local pools."""

    def __init__(self, target: ExecutionTarget) -> None:
        assert target.live is not None
        self._infra = target.live.infrastructure
        self._cfg = target.live.infrastructure.local_processes
        self._procs: list[subprocess.Popen[bytes]] = []

    def prepare(self, spec: ScenarioSpec) -> ResolvedEnvironment:
        if self._cfg is None:
            raise ValueError(
                "local_processes provider requires live.infrastructure.local_processes"
            )
        work_dir = Path(self._cfg.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        # If caller explicitly provided backend pool URLs in endpoints, wire them;
        # otherwise synthesize local CLI invocation metadata and wait for health.
        regional_urls: dict[str, str] = {}
        metrics_urls: dict[str, str] = {}
        port = self._cfg.base_port

        for ingress in spec.global_router.ingresses:
            url = f"http://127.0.0.1:{port}"
            regional_urls[ingress.region] = url
            metrics_urls[ingress.region] = f"{url}/metrics"
            cmd = [
                self._cfg.global_frontend_bin,
                "--port",
                str(port),
                "--router-policy",
                spec.global_router.policy.type.replace("_", "-"),
            ]
            if spec.global_router.policy.type == "affinity":
                cmd.extend(
                    [
                        "--region",
                        ingress.region,
                        "--headroom-factor",
                        str(spec.global_router.policy.headroom_factor),
                        "--session-idle-secs",
                        str(spec.global_router.policy.session_idle_secs),
                    ]
                )
            for idx, pool in enumerate(spec.fleet.pools):
                pool_url = self._infra.endpoints.get(
                    pool.id, f"http://127.0.0.1:{self._cfg.base_port + 100 + idx}"
                )
                cmd.extend(["--pool", f"{pool.id}={pool.model}@{pool_url}"])

            log_path = work_dir / f"{ingress.id}.log"
            log_file = log_path.open("wb")
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
            self._procs.append(proc)
            self._wait_live(url, timeout_sec=15.0)
            port += 1

        return ResolvedEnvironment(
            provider="local_processes",
            endpoints={
                name: next(iter(regional_urls.values()))
                for name in spec.global_router.endpoints
            },
            regional_endpoints=regional_urls,
            metrics_urls=metrics_urls,
        )

    @staticmethod
    def _wait_live(base_url: str, timeout_sec: float) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"{base_url}/live", timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                time.sleep(0.2)
        raise TimeoutError(f"Timed out waiting for {base_url}/live")

    def teardown(self) -> None:
        for proc in self._procs:
            proc.terminate()
        for proc in self._procs:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._procs.clear()


def _aws_json(args: list[str], region: str) -> Any:
    cmd = ["aws", *args, "--region", region, "--output", "json"]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout) if proc.stdout.strip() else {}


class AwsCdkInfraAdapter:
    """Discovers and reuses layered Global Router CDK stacks (PR #18331 layout) via AWS CLI.

    Supports reusing existing `sachal-gr-*` / `sachal-global-router-*` stacks across
    multiple regions, resolving internal Global Frontend ALBs, PoolRelay NLB outputs,
    and regional bastions for SSM-coordinated multi-region load generation.
    """

    def __init__(self, target: ExecutionTarget) -> None:
        assert target.live is not None
        self._cfg: AwsCdkConfig = target.live.infrastructure.aws_cdk or AwsCdkConfig()
        self._infra = target.live.infrastructure
        self._started_bastions: list[tuple[str, str]] = []

    def prepare(self, spec: ScenarioSpec) -> ResolvedEnvironment:
        regions = list(dict.fromkeys([*self._cfg.regions, *spec.topology.regions]))
        # Filter to regions configured in AwsCdkConfig when reusing existing stacks
        if self._cfg.reuse_existing:
            regions = [r for r in regions if r in self._cfg.regions]

        regional_endpoints: dict[str, str] = dict(self._infra.regional_endpoints)
        metrics_urls: dict[str, str] = dict(self._infra.metrics_urls)
        bastions: dict[str, str] = {}
        discovered_pools: dict[str, list[dict[str, Any]]] = {}
        stacks_meta: dict[str, Any] = {}

        for region in regions:
            # 1. Discover CloudFormation stacks matching stack_prefix (e.g. `sachal-gr`)
            stacks_resp = _aws_json(
                [
                    "cloudformation",
                    "list-stacks",
                    "--stack-status-filter",
                    "CREATE_COMPLETE",
                    "UPDATE_COMPLETE",
                    "UPDATE_ROLLBACK_COMPLETE",
                ],
                region,
            )
            matching_stacks = [
                s["StackName"]
                for s in stacks_resp.get("StackSummaries", [])
                if s["StackName"].startswith(self._cfg.stack_prefix)
            ]
            stacks_meta[region] = matching_stacks

            # 2. Discover internal Global Router ALB (created by PR #18331 `global` layer ingress)
            if region not in regional_endpoints:
                lbs = _aws_json(["elbv2", "describe-load-balancers"], region).get(
                    "LoadBalancers", []
                )
                router_alb = next(
                    (
                        lb
                        for lb in lbs
                        if "grglobal-grrouter" in lb.get("LoadBalancerName", "")
                        and lb.get("State", {}).get("Code") == "active"
                    ),
                    None,
                )
                if router_alb is not None:
                    url = f"http://{router_alb['DNSName']}"
                    regional_endpoints[region] = url
                    metrics_urls.setdefault(region, f"{url}/metrics")

            # 3. Discover pool FrontendUrl outputs from `*-pool-*` stacks
            pools_in_region: list[dict[str, Any]] = []
            for stack_name in matching_stacks:
                if "-pool-" not in stack_name:
                    continue
                desc = _aws_json(
                    ["cloudformation", "describe-stacks", "--stack-name", stack_name],
                    region,
                )
                outputs = {
                    o["OutputKey"]: o["OutputValue"]
                    for o in desc.get("Stacks", [{}])[0].get("Outputs", [])
                }
                pools_in_region.append({"stack": stack_name, "outputs": outputs})
            discovered_pools[region] = pools_in_region

            # 4. Discover regional bastion for SSM execution (e.g. `sachal-ohio-bastion`)
            bastion_prefix = (
                self._cfg.bastion_prefix or self._cfg.stack_prefix.split("-")[0]
            )
            instances_resp = _aws_json(
                [
                    "ec2",
                    "describe-instances",
                    "--filters",
                    f"Name=tag:Name,Values={bastion_prefix}-*bastion*",
                ],
                region,
            )
            for res in instances_resp.get("Reservations", []):
                for inst in res.get("Instances", []):
                    state = inst.get("State", {}).get("Name")
                    if state in ("running", "stopped"):
                        bastions[region] = inst["InstanceId"]
                        break

        endpoints = dict(self._infra.endpoints)
        for ep_name in spec.global_router.endpoints:
            if ep_name not in endpoints and regional_endpoints:
                endpoints[ep_name] = next(iter(regional_endpoints.values()))

        return ResolvedEnvironment(
            provider="aws_cdk",
            endpoints=endpoints,
            regional_endpoints=regional_endpoints,
            metrics_urls=metrics_urls,
            bastion_instances=bastions,
            discovered_pools=discovered_pools,
            metadata={"stacks": stacks_meta, "stack_prefix": self._cfg.stack_prefix},
        )

    def ensure_bastions_online(
        self, bastions: dict[str, str], timeout_sec: float = 180.0
    ) -> None:
        """Start any stopped regional bastions and wait until SSM reports them Online."""
        for region, instance_id in bastions.items():
            desc = _aws_json(
                ["ec2", "describe-instances", "--instance-ids", instance_id], region
            )
            state = desc["Reservations"][0]["Instances"][0]["State"]["Name"]
            if state == "stopped":
                _aws_json(
                    ["ec2", "start-instances", "--instance-ids", instance_id], region
                )
                self._started_bastions.append((region, instance_id))

        deadline = time.monotonic() + timeout_sec
        pending = dict(bastions)
        while pending and time.monotonic() < deadline:
            for region, instance_id in list(pending.items()):
                info = _aws_json(
                    [
                        "ssm",
                        "describe-instance-information",
                        "--filters",
                        f"Key=InstanceIds,Values={instance_id}",
                    ],
                    region,
                )
                items = info.get("InstanceInformationList", [])
                if items and items[0].get("PingStatus") == "Online":
                    pending.pop(region)
            if pending:
                time.sleep(5.0)
        if pending:
            raise TimeoutError(f"Bastions did not come Online in SSM: {pending}")

    def teardown(self) -> None:
        # Leave existing user-owned stacks untouched; only stop bastions we started if desired.
        return None


def export_cdk_environment_config(
    spec: ScenarioSpec,
    *,
    account: str,
    stack_prefix: str,
    image_tag: str = "tested-revision",
    cluster_refs: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Compile a ScenarioSpec into PR #18331 `testing/environments/*.json` layout."""
    cluster_refs = cluster_refs or {}
    home_region = spec.topology.regions[0]
    replica_regions = spec.topology.regions[1:]
    regions_out: list[dict[str, Any]] = []

    for region in spec.topology.regions:
        ingress = next(
            (i for i in spec.global_router.ingresses if i.region == region), None
        )
        pools_in_region = [p for p in spec.fleet.pools if p.region == region]
        cluster_ref = cluster_refs.get(
            region,
            {
                "name": f"{stack_prefix}-{region}",
                "region": region,
            },
        )
        region_entry: dict[str, Any] = {
            "id": region,
            "global": {
                "name": "gr",
                "namespace": "gr-global",
                "cluster": cluster_ref,
                "frontendImage": f"dynamo-global-frontend:{image_tag}",
                "discoveryImage": f"dynamo-global-discovery:{image_tag}",
                "frontendReplicas": ingress.replicas if ingress else 1,
                "discoveryReplicas": 2,
                "discoveryMode": "registrations",
                "affinityScope": spec.global_router.policy.affinity_store.scope,
                "affinityTimeoutMs": spec.global_router.policy.affinity_store.timeout_ms,
                "headroomFactor": spec.global_router.policy.headroom_factor,
                "sessionIdleSecs": spec.global_router.policy.session_idle_secs,
            },
            "pools": [
                {
                    "name": pool.id.split("/")[-1],
                    "namespace": "gr-pools",
                    "clusterId": region,
                    "discoveryUrl": "http://gr-discovery.gr-global.svc:8080",
                    "relayImage": f"dynamo-runtime:{image_tag}",
                    "relayReplicas": pool.relay.replicas,
                    "frontendServiceName": f"{pool.id.split('/')[-1]}-frontend",
                    "discoveryMode": "registrations",
                    "workload": {
                        "image": f"dynamo-runtime:{image_tag}",
                        "model": pool.model,
                        "mode": pool.engine.mode,
                        "workers": pool.engine.replicas,
                        "speedup": pool.engine.speedup_ratio,
                    },
                }
                for pool in pools_in_region
            ],
        }
        regions_out.append(region_entry)

    return {
        "account": account,
        "name": f"{stack_prefix}-{spec.name}",
        "stores": {
            "homeRegion": home_region,
            "replicaRegions": replica_regions,
            "affinityTableName": f"{stack_prefix}-affinity",
            "discoveryTableName": f"{stack_prefix}-discovery",
        },
        "regions": regions_out,
    }


def make_infra_adapter(target: ExecutionTarget) -> InfrastructureAdapter:
    assert target.live is not None
    provider = target.live.infrastructure.provider
    if provider == "existing":
        return ExistingInfraAdapter(target)
    if provider == "local_processes":
        return LocalProcessesInfraAdapter(target)
    if provider == "aws_cdk":
        return AwsCdkInfraAdapter(target)
    raise NotImplementedError(
        f"Infrastructure provider {provider!r} is not implemented in v0.1 live runner yet"
    )
