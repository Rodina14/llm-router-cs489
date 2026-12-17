# LLM Router — Team Sharing Edition

This is a sanitized copy of the completed university project. It is intended for private collaboration, not as a public redistribution license.

## Included
- Baseline and proposed routing algorithms, experiment scripts and requirements.
- The project datasets and prepared training, validation and test splits, predictions and evaluation results.
- Trained router artifacts (joblib), charts and reports.
- Website, backend, APIs and sanitized Azure deployment templates and bootstrap scripts.
- The optional pilot preparation files from the original archive (no new pilot inference results are implied).

## Privacy and deployment
The original Azure subscription ID, managed identity client ID, resource group, environment, identity name and storage account were replaced with `YOUR_...` placeholders in the deployment files. No personal website URL or website password is supplied. The original storage synchronization helper (`env.sh`) and obsolete deployment templates were omitted.

The deployment templates are examples, not ready-to-run configurations. Replace all placeholders (including those in embedded bootstrap code) with your own authorized Azure resource values, choose a unique storage account, configure permissions and secrets, and review resource usage before deploying. Do not use someone else's Azure resources. Generic internal service names, model names and the region were retained for architectural reproducibility. Azure deployment was not re-tested after redaction.

## Dataset and model safety
The 225 MB raw RouterBench parquet was omitted as its redistribution terms have not been verified and the completed baseline/proposed experiments use the smaller project datasets. The original dataset description is retained for attribution. The included question datasets and prediction files are still subject to their respective source licenses; verify these before redistribution, especially public posting.

The trained joblib artifacts are included unchanged from the supplied project; never load pickle/joblib files from an untrusted source. The Qwen model weights are not part of this archive.

## Results interpretation
The main experimental comparison uses historical inference outcomes and latencies, with router overhead measured on Azure. The Azure website smoke tests establish functional deployment; they do not constitute a full live inference benchmark. Latency is a computational cost proxy, not a direct monetary cost measurement.
