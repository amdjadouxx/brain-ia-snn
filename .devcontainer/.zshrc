# Brain IA Proj — zsh config

export PATH="$HOME/.local/bin:$PATH"

# Streamlit shortcut
alias run="streamlit run app.py"

# Graphify shortcuts
alias gf="graphify"
alias gfb="graphify . --update"

# Pretty git log
alias gl="git log --oneline --graph --decorate"

# Python
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# Torch cache inside volume
export TORCH_HOME="/home/vscode/.cache/torch"
