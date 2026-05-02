import os
import streamlit as st
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms

from snn_model import SNN, train, run_inference, FASHION_MNIST_CLASSES, NUM_STEPS, HIDDEN_SIZE

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SNN — FashionMNIST Demo",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Réseau de Neurones à Impulsions — FashionMNIST")
st.caption("Encodage temporel Rate-Coding · Surrogate Gradient · snnTorch + PyTorch")

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Load dataset (cached) ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Téléchargement FashionMNIST…")
def load_dataset():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)


# ── Train / load model (cached) ────────────────────────────────────────────────
MODEL_PATH = "snn_weights.pt"

@st.cache_resource(show_spinner="Chargement / entraînement du modèle SNN…")
def get_model():
    model = SNN().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
    else:
        model = train(model, DEVICE)
        torch.save(model.state_dict(), MODEL_PATH)
    return model


dataset = load_dataset()
model = get_model()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("🖼️ Sélection de l'image")

idx = st.sidebar.slider(
    "Index d'image (test set)", min_value=0, max_value=len(dataset) - 1, value=0, step=1
)

img_tensor, true_label = dataset[idx]  # (1, 28, 28), int

filter_class = st.sidebar.selectbox(
    "Filtrer par classe (optionnel)",
    options=["— toutes —"] + FASHION_MNIST_CLASSES,
)

if filter_class != "— toutes —":
    target = FASHION_MNIST_CLASSES.index(filter_class)
    candidates = [i for i in range(len(dataset)) if dataset[i][1] == target]
    if candidates:
        idx = st.sidebar.slider(
            f"Image parmi « {filter_class} »",
            min_value=0, max_value=len(candidates) - 1, value=0,
        )
        img_tensor, true_label = dataset[candidates[idx]]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Vraie étiquette :** `{FASHION_MNIST_CLASSES[true_label]}`")
st.sidebar.markdown(f"**Device :** `{DEVICE}`")
st.sidebar.markdown(f"**Pas de temps :** `{NUM_STEPS}`")
st.sidebar.markdown(f"**Neurones cachés :** `{HIDDEN_SIZE}`")

# ── Run inference ──────────────────────────────────────────────────────────────
result = run_inference(model, img_tensor, DEVICE)

# ── Main layout ────────────────────────────────────────────────────────────────
col_img, col_pred = st.columns([1, 1])

with col_img:
    st.subheader("Image d'entrée")
    raw = img_tensor.squeeze().numpy()
    raw_display = (raw * 0.5 + 0.5)  # denorm → [0, 1]
    fig_img, ax_img = plt.subplots(figsize=(3, 3))
    ax_img.imshow(raw_display, cmap="gray", vmin=0, vmax=1)
    ax_img.axis("off")
    st.pyplot(fig_img, use_container_width=False)
    plt.close(fig_img)

with col_pred:
    st.subheader("Prédiction du SNN")
    correct = result.predicted_class == true_label
    badge = "✅" if correct else "❌"

    st.metric(
        label=f"{badge} Classe prédite",
        value=result.class_name,
        delta=f"Vraie : {FASHION_MNIST_CLASSES[true_label]}" if not correct else "Correct !",
    )
    st.progress(result.confidence, text=f"Confiance : {result.confidence:.1%}")

    st.markdown("---")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Votes (somme spikes)", f"{NUM_STEPS}")
    col_m2.metric("Couche cachée", f"{HIDDEN_SIZE} neurones")

# ── Neuromorphic analysis ──────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🧠 Analyse Neuromorphique")

an_col1, an_col2 = st.columns([3, 1])

with an_col1:
    st.markdown("**Raster Plot — Décharges neuronales (couche cachée)**")

    spike_np = result.spike_record.numpy()  # (num_steps, hidden_size)

    # Show a representative subset of neurons for readability
    n_neurons_display = min(100, HIDDEN_SIZE)
    spike_subset = spike_np[:, :n_neurons_display]

    fig_raster, ax = plt.subplots(figsize=(10, 4), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")

    for neuron_idx in range(n_neurons_display):
        spike_times = np.where(spike_subset[:, neuron_idx] > 0)[0]
        if spike_times.size > 0:
            ax.scatter(
                spike_times,
                [neuron_idx] * len(spike_times),
                marker="|",
                s=20,
                color="#00D4FF",
                linewidths=0.8,
                alpha=0.8,
            )

    ax.set_xlim(-0.5, NUM_STEPS - 0.5)
    ax.set_ylim(-1, n_neurons_display)
    ax.set_xlabel("Pas de temps", color="white", fontsize=10)
    ax.set_ylabel("Neurone #", color="white", fontsize=10)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    st.pyplot(fig_raster, use_container_width=True)
    plt.close(fig_raster)

with an_col2:
    st.markdown("**Efficacité Énergétique**")

    sparsity_pct = result.sparsity * 100
    st.metric(
        label="Sparsité (neurones silencieux)",
        value=f"{sparsity_pct:.1f}%",
        help="Pourcentage de neurones n'ayant PAS émis de spike. Plus c'est élevé, plus le réseau est économe.",
    )

    # Mini activity heatmap
    st.markdown("**Activité cumulée par neurone**")
    firing_rate = result.spike_record.numpy().mean(axis=0)  # (hidden_size,)
    fig_heat, ax_h = plt.subplots(figsize=(2, 5), facecolor="#0E1117")
    ax_h.set_facecolor("#0E1117")
    side = int(np.ceil(np.sqrt(HIDDEN_SIZE)))
    padded = np.pad(firing_rate, (0, side * side - len(firing_rate)), constant_values=np.nan)
    heatmap = padded.reshape(side, side)
    im = ax_h.imshow(heatmap, cmap="plasma", vmin=0, vmax=1, aspect="auto")
    ax_h.axis("off")
    fig_heat.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="white")
    st.pyplot(fig_heat, use_container_width=True)
    plt.close(fig_heat)

# ── Activity distribution ──────────────────────────────────────────────────────
with st.expander("📊 Distribution d'activité détaillée"):
    firing_counts = result.spike_record.numpy().sum(axis=0)  # spikes per neuron over time
    fig_hist, ax_hist = plt.subplots(figsize=(8, 3), facecolor="#0E1117")
    ax_hist.set_facecolor("#0E1117")
    ax_hist.hist(firing_counts, bins=30, color="#FF6B6B", edgecolor="#222", alpha=0.85)
    ax_hist.set_xlabel("Nombre de spikes (sur tous les pas)", color="white")
    ax_hist.set_ylabel("Nombre de neurones", color="white")
    ax_hist.tick_params(colors="white")
    for spine in ax_hist.spines.values():
        spine.set_edgecolor("#444")
    ax_hist.axvline(firing_counts.mean(), color="#FFD700", linestyle="--", linewidth=1.5,
                    label=f"Moyenne : {firing_counts.mean():.1f}")
    ax_hist.legend(facecolor="#1E1E2E", labelcolor="white")
    st.pyplot(fig_hist, use_container_width=True)
    plt.close(fig_hist)
