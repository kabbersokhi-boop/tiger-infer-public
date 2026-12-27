# Security policy

TigerInfer is intended for trusted local use. Bind the workbench to loopback. A browser-scoped cache namespace is not a production authentication or tenant boundary. Do not expose the service on an internet interface or through an unauthenticated reverse proxy.

Use only the pinned model assets and review hash or parser failures before retrying. Keep weights immutable during use. Treat model output as untrusted data. Local API clients should observe the [streaming and cancellation contract](docs/STREAMING_API.md).

Report suspected problems privately to the repository owner through your existing contact channel. Include affected commit, environment, bounded reproduction and impact. Remove weights, tokens, personal data and credentials from attachments. Do not disclose suspected credentials through an issue or pull request. No security response SLA is offered for the alpha.
