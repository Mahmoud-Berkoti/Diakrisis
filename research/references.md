# Research basis

| Source | Use in Diakrisis |
| --- | --- |
| [Chen et al., StruQ](https://www.usenix.org/conference/usenixsecurity25/presentation/chen-sizhe) | Motivates separating the task from repository text and training a model to preserve this distinction. Diakrisis tests its own serialization and a small instruction-tuned model. |
| [Chen et al., SecAlign](https://arxiv.org/abs/2410.05451) | Motivates a precise distinction between the correct task response and the outcome requested by an injected instruction. Preference optimization is outside the primary experiment. |
| [Debenedetti et al., AgentDojo](https://arxiv.org/abs/2406.13352) | Motivates separate measures of ordinary task utility and security failures. The Diakrisis reviewer only produces a structured code assessment. |
| [Ding et al., PrimeVul](https://arxiv.org/abs/2403.18624) | Motivates pairing vulnerable and fixed code and auditing duplication across splits. This study generates its own Python fixtures. |
| [NIST, Adversarial Machine Learning Taxonomy](https://csrc.nist.gov/pubs/ai/100/2/e2025/final) | Terminology for model integrity and adversarial inputs. Repository text changes at inference time. The experiment owner controls training labels. |
| [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/) | Background on application trust boundaries. |
| [NIST Software Assurance Reference Dataset](https://samate.nist.gov/SARD/) | Potential independent corpus for future external validation. No SARD examples enter this benchmark. |
| [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Source for the base checkpoint, architecture and Apache-2.0 license. The training config identifies the exact revision. |
