```mermaid
flowchart LR
  entry((Entry)) --> supervisor([Supervisor])
  supervisor --> router{{Router}}
  router -->|agent=Cleaning| clean[Cleaning Agent]
  router -->|agent=Topology| topo[Topology Agent]
  router -->|agent=Subgraph| subg[Subgraph Agent]
  clean -->|done| router
  topo -->|done| router
  subg -->|done| router
  router -.->|Re-plan| supervisor
  router -->|No tasks left| end((End))
```
