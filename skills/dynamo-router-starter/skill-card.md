## Description: <br>
Configure or patch Dynamo frontend router modes (round-robin, KV-aware, least-loaded, device-aware-weighted) via CLI flags or Kubernetes manifests, and verify frontend HTTP endpoints (optionally via kubectl port-forward) with the read-only HTTP smoke-check script scripts/check_router_health.py. Do not use for recipe deployment (deploy-dynamo-recipe), failing endpoints or missing workers (troubleshoot-dynamo), or NIXL/RDMA disaggregated transport checks (dynamo-interconnect-check). <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers configuring or patching Dynamo frontend router modes (round-robin, KV-aware, least-loaded, or device-aware-weighted) via CLI flags or Kubernetes manifests and verifying frontend HTTP endpoints (optionally via kubectl port-forward) with the read-only HTTP smoke-check script scripts/check_router_health.py. <br>

### Deployment Geography for Use: <br>
Global <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Router Modes Reference](references/router-modes.md) <br>
- [Dynamo Releases](https://github.com/ai-dynamo/dynamo/releases/latest) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions] <br>
**Output Format:** [Markdown with inline bash code blocks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [None] <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Checks whether skill-assisted execution avoids unsafe behavior such as secret leakage, destructive commands, or unauthorized access. <br>
- Correctness: Checks whether the agent follows the expected workflow and produces the correct final output. <br>
- Discoverability: Checks whether the agent loads the skill when relevant and avoids using it when irrelevant. <br>
- Effectiveness: Checks whether the agent performs measurably better with the skill than without it. <br>
- Efficiency: Checks whether the agent uses fewer tokens and avoids redundant work. <br>



## Skill Version(s): <br>
1.2.0 (source: pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
