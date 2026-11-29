# Activité pratique n° 4 · Architecture Transformer

## Compte rendu d’exécution

**Adam ELMERABET · Groupe G4 · IA Générative Multi Modale**

[Consulter le rapport PDF de l’activité 4](./Compte-rendu-execution-activite-4.pdf)

Le rapport présente les essais RNN, LSTM et GRU, la prévision de consommation électrique sur des mesures UCI et les vérifications MiniGPT et MiniBERT. Les captures proviennent de JupyterLab et de son terminal pendant les essais.

## Exécution locale

Depuis la racine du dépôt, installer les dépendances et ouvrir JupyterLab.

```powershell
python -m pip install torch numpy pandas matplotlib transformers jupyterlab nbformat nbclient
python -m jupyterlab
```

Ouvrir `devoir4_ameliore.ipynb` et exécuter les cellules dans l’ordre. Les modèles GPT-2 et BERT multilingue doivent être disponibles auprès de Hugging Face ou dans le cache local. L’exercice de consommation utilise `household_power_consumption.txt` s’il se trouve dans le répertoire de travail.
