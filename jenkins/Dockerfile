FROM jenkins/jenkins:lts

USER root

# System dependencies + Docker CLI + kubectl
RUN apt-get update && \
    apt-get install -y \
        python3 python3-pip python3-venv \
        curl wget lsb-release gnupg \
        build-essential && \
    # Docker CLI
    curl -fsSL https://download.docker.com/linux/debian/gpg | gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/debian $(lsb_release -cs) stable" | \
        tee /etc/apt/sources.list.d/docker.list > /dev/null && \
    apt-get update && \
    apt-get install -y docker-ce-cli && \
    # kubectl
    curl -LO "https://dl.k8s.io/release/v1.32.2/bin/linux/amd64/kubectl" && \
    chmod +x kubectl && mv kubectl /usr/local/bin/kubectl && \
    # Cleanup
    apt-get clean && rm -rf /var/lib/apt/lists/*

USER jenkins