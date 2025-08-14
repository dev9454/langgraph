```mermaid
flowchart LR
  classDef start fill:#4dabf7,color:#fff,stroke:#2f69a3
  classDef end   fill:#ff6b6b,color:#fff,stroke:#a33a3a
  classDef ctrl  fill:#ffd43b,stroke:#b38e00
  classDef route fill:#69db7c,stroke:#2f8f46
  classDef agent fill:#d0bfff,stroke:#8a6ac8

  entry((Entry)):::start
  supervisor([Supervisor]):::ctrl
  router{{Router}}:::route
  clean[Cleaning Agent]:::agent
  topo[Topology Agent]:::agent
  subg[Subgraph Agent]:::agent
  end_node((End)):::end

  entry --> supervisor
  supervisor --> router
  router -->|agent=Cleaning| clean
  router -->|agent=Topology| topo
  router -->|agent=Subgraph| subg
  clean -->|done| router
  topo -->|done| router
  subg -->|done| router
  router -.->|Re-plan| supervisor
  router -->|No tasks left| end_node
```
