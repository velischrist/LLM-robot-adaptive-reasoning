# Project context

This is a Stanford CS238 Final Project on adaptive reasoning for LLM-controlled robot manipulation.

- Read `CS238_FinalProject_Proposal.pdf` for the research motivation and formulation, and `IMPLEMENTATION_PLAN.md` for the current scope and implementation steps. Both are in the repository root; the plan reflects decisions made after the proposal.
- Use CaP-X with one Robosuite Franka cube-stacking task in simulation. The primary method is a Q-learning supervisor choosing **continue**, **fast planning**, or **deep planning** to balance task success and total execution time, including inference latency.
- Work one plan step at a time. Explain changes concisely, demonstrate each checkpoint, and review it with the user before advancing so they understand the implementation.
- Keep experiments reproducible: record configurations, seeds, dependency revisions, and timing conventions; keep training, validation, and test scenarios separate.
- Ground research claims in verified sources and distinguish prior work from our contribution. Keep API keys and credentials out of version control.
- Read `CAPX_GUIDE.md` for CaP-X run commands, simulation structure, and output locations.
- Read and update `PROGRESS.md` for a concise record of completed work and the next checkpoint.
