# COMMANDS_LOG
## Local (PowerShell)
- ssh -i C:\LLM_Router_AWS\keys\labsuser.pem -o ServerAliveInterval=30 ec2-user@<EC2_PUBLIC_IP>
- scp -i C:\LLM_Router_AWS\keys\labsuser.pem <file> ec2-user@<EC2_PUBLIC_IP>:~/
## EC2
- sudo dnf install -y docker zip unzip; sudo systemctl enable --now docker; sudo usermod -aG docker ec2-user
- Docker Compose plugin installed in /usr/local/lib/docker/cli-plugins/docker-compose
- Swap: fallocate -l 4G /swapfile; mkswap; swapon; entry in /etc/fstab
- Checkpoint: ~/llm-router/deployment/aws/scripts/make_checkpoint.sh NN
