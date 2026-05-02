# Brain IA — SNN FashionMNIST Demo

Réseau de Neurones à Impulsions (SNN) interactif sur FashionMNIST, avec interface Streamlit.

## Stack

- **snnTorch** — neurones Leaky Integrate-and-Fire avec Surrogate Gradient
- **PyTorch** — backend ML
- **Streamlit** — interface web interactive
- **Rate Coding** — encodage temporel des images (25 pas de temps)

## Architecture SNN

```
Flatten → Linear(784→256) → Leaky(β=0.9) → Linear(256→10) → Leaky(β=0.9)
```

Entraînement : Surrogate Gradient `fast_sigmoid`, Adam, 3 epochs, 2000 images.

## Lancer l'app

### Via Dev Container (recommandé)

```bash
# VS Code → "Reopen in Container"
streamlit run app.py --server.address 0.0.0.0
```

### En local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Ouvrir `http://localhost:8501`.  
Premier lancement : ~30 s d'entraînement → `snn_weights.pt` sauvegardé.

## Fonctionnalités

- Sélection d'image par index ou par classe (sidebar)
- Prédiction + score de confiance
- **Raster Plot** — décharges neuronales sur 25 pas de temps
- **Sparsité** — efficacité énergétique du réseau (% neurones silencieux)
- Heatmap d'activité cumulée + histogramme de distribution

## Structure

```
.
├── app.py           # Interface Streamlit
├── snn_model.py     # Architecture SNN + inférence
├── requirements.txt
└── .devcontainer/   # Config Docker dev environment
```
