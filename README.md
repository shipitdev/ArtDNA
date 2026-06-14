# StyleDNA

StyleDNA is a creative-work fingerprinting engine with four core capabilities: Authentication, Ghostwriting Detection, Career Evolution Mapping, and Style Transfer. It operates across two domains: written text and music.

## Evaluation Benchmarks Targets

### Text Authentication
- **PAN 2024 Authorship Attribution** — target: F1 > 0.85 on hard subset
- **IMDb62 dataset** — target: >95% accuracy
- **Blog Authorship Corpus** — target: >87%
- **Cross-genre test** — target: >75% attribution rate

### Ghostwriting Detection
- **AIG-ASAP dataset** — target: detect AI-ghost with >90% accuracy
- **PAN Authorship Verification** — target: AUC > 0.90

### Career Evolution
- **Stylochronometry task:** Spearman rank correlation > 0.80

### Music Attribution
- **GiantMIDI-Piano** — target >85%
- **Audio genre/artist fingerprinting:** target EER < 5%
