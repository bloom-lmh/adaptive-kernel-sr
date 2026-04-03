# SUB-AGENT

Use sub-agents only when explicitly authorized by the user.

If delegation is allowed, prefer:

- read-only exploration of logs or configs
- bounded code changes with a disjoint write scope
- evaluation or result summarization that does not block the immediate next local step

Do not delegate the primary benchmark-control loop unless the user explicitly asks for parallel agent work.
