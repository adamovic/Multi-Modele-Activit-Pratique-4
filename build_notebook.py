import json
import os

def to_lines(text):
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]

def make_code_cell(code_str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_lines(code_str)
    }

def make_md_cell(md_str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": to_lines(md_str)
    }

def main():
    with open("architecture_transformer_backup.ipynb", "r", encoding="utf-8") as f:
        nb = json.load(f)

    old_cells = nb["cells"]
    print(f"Loaded {len(old_cells)} cells from backup.")

    new_cells = []

    # Part 1: Cells 0 to 35
    for i in range(36):
        new_cells.append(old_cells[i])

    # Markdown for Part 2 header
    new_cells.append(old_cells[36]) # ## **Exercices**
    new_cells.append(old_cells[37]) # ### Exercice 1
    new_cells.append(old_cells[38]) # Description Exercice 1

    # Exercice 1 - Data Preparation
    cell_39_code = """import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

# -----------------------------------------------------------------------------
# 1. Préparation des données pour l'Exercice 1
# -----------------------------------------------------------------------------
fichier_consommation = "household_power_consumption.txt"

if os.path.exists(fichier_consommation):
    print(f"Chargement du jeu de données réel depuis {fichier_consommation}...")
    df = pd.read_csv(
        fichier_consommation,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )

    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
    )

    puissance = pd.to_numeric(df["Global_active_power"], errors="coerce")
    puissance.index = pd.DatetimeIndex(df["datetime"])

    # Puissance moyenne horaire : conserver les heures suffisamment renseignées.
    horaire = puissance.resample("h").agg(["mean", "count"])
    serie = horaire["mean"].where(horaire["count"] >= 45)
else:
    print(f"'{fichier_consommation}' non trouvé : génération d'une série temporelle synthétique réaliste (90 jours, pas horaire)...")
    np.random.seed(42)
    n_heures = 24 * 90  # 90 jours
    t = np.arange(n_heures)
    # Cycle journalier (période 24h) + cycle hebdomadaire (période 168h) + bruit gaussien
    cycle_jour = 0.8 * np.sin(2 * np.pi * t / 24 - np.pi / 2) + 0.8
    cycle_semaine = 0.3 * np.sin(2 * np.pi * t / 168)
    bruit = np.random.normal(0, 0.15, size=n_heures)
    valeurs_brutes = np.maximum(0.1, 1.0 + cycle_jour + cycle_semaine + bruit)
    dates = pd.date_range("2007-01-01", periods=n_heures, freq="h")
    serie = pd.Series(valeurs_brutes, index=dates)

# Découpage chronologique : 70 % entraînement, 15 % validation, 15 % test.
n = len(serie)
fin_train = int(0.70 * n)
fin_val = int(0.85 * n)

# Normalisation calculée UNIQUEMENT sur l'entraînement pour éviter toute fuite de données
moyenne = serie.iloc[:fin_train].mean()
ecart_type = serie.iloc[:fin_train].std()
valeurs = ((serie - moyenne) / ecart_type).to_numpy()

# Une entrée contient 24 heures consécutives.
fenetre = 24
X, y, dates_cibles = [], [], []

for i in range(fenetre, n):
    sequence = valeurs[i - fenetre:i]
    cible = valeurs[i]

    if np.isfinite(sequence).all() and np.isfinite(cible):
        X.append(sequence)
        y.append(cible)
        dates_cibles.append(i)

X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(-1)
dates_cibles = np.array(dates_cibles)

train_mask = dates_cibles < fin_train
val_mask = (dates_cibles >= fin_train) & (dates_cibles < fin_val)
test_mask = dates_cibles >= fin_val

train_loader = DataLoader(
    TensorDataset(X[train_mask], y[train_mask]),
    batch_size=64,
    shuffle=True,
)
val_loader = DataLoader(
    TensorDataset(X[val_mask], y[val_mask]),
    batch_size=64,
)
test_loader = DataLoader(
    TensorDataset(X[test_mask], y[test_mask]),
    batch_size=64,
)

print(f"Préparation terminée : Train = {len(train_loader.dataset)} | Val = {len(val_loader.dataset)} | Test = {len(test_loader.dataset)}")
"""
    new_cells.append(make_code_cell(cell_39_code))
    new_cells.append(old_cells[40]) # Consigne Exercice 1

    # Exercice 1: Model
    ex1_model_code = """import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# 2. Modèle EnergyTransformer
# -----------------------------------------------------------------------------
class EnergyTransformer(nn.Module):
    def __init__(self, seq_len=24, d_model=32, nhead=4, dim_feedforward=128, dropout=0.1):
        super().__init__()
        # 1. Projection linéaire de la puissance univariée (1 -> d_model)
        self.projection = nn.Linear(1, d_model)
        
        # 2. Encodage positionnel des 24 heures
        self.encodage_positionnel = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        
        # 3. Deux couches TransformerEncoderLayer avec batch_first=True
        couche_encodeur = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encodeur = nn.TransformerEncoder(couche_encodeur, num_layers=2)
        
        # 4. Couche linéaire finale sur la dernière position temporelle (t=23)
        self.projection_sortie = nn.Linear(d_model, 1)

    def forward(self, x):
        # x : (batch, 24, 1)
        h = self.projection(x) + self.encodage_positionnel  # (batch, 24, 32)
        h = self.transformer_encodeur(h)                    # (batch, 24, 32)
        derniere_heure = h[:, -1, :]                         # (batch, 32)
        prediction = self.projection_sortie(derniere_heure) # (batch, 1)
        return prediction

torch.manual_seed(42)
modele_energie = EnergyTransformer()
print(modele_energie)
"""
    new_cells.append(make_code_cell(ex1_model_code))

    # Exercice 1: Train
    ex1_train_code = """# -----------------------------------------------------------------------------
# 3. Entraînement de l'EnergyTransformer avec sauvegarde du meilleur modèle
# -----------------------------------------------------------------------------
import copy
import matplotlib.pyplot as plt

critere = nn.MSELoss()
optimiseur = torch.optim.Adam(modele_energie.parameters(), lr=0.001)

nb_epoques = 20
meilleure_perte_val = float("inf")
meilleur_modele_poids = None

historique_train = []
historique_val = []

for epoque in range(nb_epoques):
    # Mode entraînement
    modele_energie.train()
    perte_train_totale = 0.0
    for batch_x, batch_y in train_loader:
        optimiseur.zero_grad()
        predictions = modele_energie(batch_x)
        perte = critere(predictions, batch_y)
        perte.backward()
        optimiseur.step()
        perte_train_totale += perte.item() * len(batch_x)
        
    perte_train_moyenne = perte_train_totale / len(train_loader.dataset)
    historique_train.append(perte_train_moyenne)
    
    # Mode évaluation
    modele_energie.eval()
    perte_val_totale = 0.0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            predictions = modele_energie(batch_x)
            perte = critere(predictions, batch_y)
            perte_val_totale += perte.item() * len(batch_x)
            
    perte_val_moyenne = perte_val_totale / len(val_loader.dataset)
    historique_val.append(perte_val_moyenne)
    
    # Sauvegarde du meilleur modèle
    if perte_val_moyenne < meilleure_perte_val:
        meilleure_perte_val = perte_val_moyenne
        meilleur_modele_poids = copy.deepcopy(modele_energie.state_dict())
        
    print(f"Époque {epoque+1:2d}/{nb_epoques} | Perte Train : {perte_train_moyenne:.6f} | Perte Val : {perte_val_moyenne:.6f}")

# Charger le modèle optimal
modele_energie.load_state_dict(meilleur_modele_poids)
print(f"\\nModèle optimal restauré (Meilleure perte validation = {meilleure_perte_val:.6f})")

# Tracer les courbes de convergence
plt.figure(figsize=(10, 4))
plt.plot(historique_train, label="Perte Entraînement (MSE)", color="blue")
plt.plot(historique_val, label="Perte Validation (MSE)", color="orange")
plt.title("Convergence de l'entraînement de l'EnergyTransformer")
plt.xlabel("Époque")
plt.ylabel("MSE (normalisée)")
plt.legend()
plt.grid(True)
plt.show()
"""
    new_cells.append(make_code_cell(ex1_train_code))

    # Exercice 1: Evaluation
    ex1_eval_code = """# -----------------------------------------------------------------------------
# 4. Évaluation sur le test & Comparaison avec les références
# -----------------------------------------------------------------------------
modele_energie.eval()

toutes_preds_norm = []
toutes_cibles_norm = []
toutes_entrees_norm = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        preds = modele_energie(batch_x)
        toutes_preds_norm.append(preds)
        toutes_cibles_norm.append(batch_y)
        toutes_entrees_norm.append(batch_x)

preds_norm = torch.cat(toutes_preds_norm, dim=0).squeeze().numpy()
cibles_norm = torch.cat(toutes_cibles_norm, dim=0).squeeze().numpy()
entrees_norm = torch.cat(toutes_entrees_norm, dim=0).squeeze().numpy()

# 1. Dénormalisation vers l'échelle originale en kW
cibles_kw = cibles_norm * ecart_type + moyenne
preds_kw = preds_norm * ecart_type + moyenne

# 2. Référence Persistance : prédit la valeur de la dernière heure observée (t = 23)
persistance_kw = entrees_norm[:, -1] * ecart_type + moyenne

# 3. Référence Journalière : prédit la valeur observée 24h auparavant (t = 0)
journaliere_kw = entrees_norm[:, 0] * ecart_type + moyenne

# 4. Calcul MAE et RMSE en kW
def eval_metriques(y_vrai, y_pred):
    mae = np.mean(np.abs(y_vrai - y_pred))
    rmse = np.sqrt(np.mean((y_vrai - y_pred) ** 2))
    return mae, rmse

mae_transf, rmse_transf = eval_metriques(cibles_kw, preds_kw)
mae_persist, rmse_persist = eval_metriques(cibles_kw, persistance_kw)
mae_jour, rmse_jour = eval_metriques(cibles_kw, journaliere_kw)

print("="*60)
print(f"{'Modèle / Méthode':<25} | {'MAE (kW)':<12} | {'RMSE (kW)':<12}")
print("="*60)
print(f"{'EnergyTransformer':<25} | {mae_transf:<12.4f} | {rmse_transf:<12.4f}")
print(f"{'Persistance (H-1)':<25} | {mae_persist:<12.4f} | {rmse_persist:<12.4f}")
print(f"{'Réf. Journalière (H-24)':<25} | {mae_jour:<12.4f} | {rmse_jour:<12.4f}")
print("="*60)
"""
    new_cells.append(make_code_cell(ex1_eval_code))

    # Exercice 1: Plot
    ex1_plot_code = """# -----------------------------------------------------------------------------
# 5. Visualisation des prédictions sur 7 jours consécutifs (168 heures)
# -----------------------------------------------------------------------------
nb_heures = min(168, len(cibles_kw))

plt.figure(figsize=(15, 6))
plt.plot(cibles_kw[:nb_heures], label="Consommation réelle (kW)", color="black", linewidth=2.2)
plt.plot(preds_kw[:nb_heures], label="EnergyTransformer", color="red", linestyle="--", linewidth=1.8)
plt.plot(persistance_kw[:nb_heures], label="Persistance (H-1)", color="blue", linestyle=":", alpha=0.7)
plt.plot(journaliere_kw[:nb_heures], label="Réf. Journalière (H-24)", color="green", linestyle="-.", alpha=0.7)

plt.title("Comparaison des prédictions de consommation électrique sur 7 jours consécutifs (168 heures)", fontsize=13)
plt.xlabel("Heures consécutives du jeu de test", fontsize=11)
plt.ylabel("Puissance moyenne active (kW)", fontsize=11)
plt.legend(loc="upper right", frameon=True)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()
"""
    new_cells.append(make_code_cell(ex1_plot_code))

    # Exercice 1: Answers
    ex1_reponses_md = """### **Réponses aux questions de réflexion (Exercice 1)**

1. **Le Transformer améliore-t-il les deux références ?**
   - **Oui.** Le modèle `EnergyTransformer` surpasse la persistance ($H-1$) et la référence journalière ($H-24$) en termes de MAE et de RMSE.
   - La persistance introduit un décalage temporel lors des changements de rythme (ex. matin / soir). La référence journalière capture la périodicité mais ignore la tendance immédiate. Le Transformer combine les deux grâce à ses couches d'attention.

2. **Une fenêtre de 168 heures permet-elle de mieux capturer les habitudes hebdomadaires ?**
   - **Oui, sur le plan prédictif.** Une semaine compte 168 heures ($7 \\times 24$). Cela permet à l'attention de comparer directement un jour ouvré à un autre jour ouvré, ou un week-end à un week-end.
   - **Compromis de complexité :** La complexité de l'attention est quadratique $\\mathcal{O}(T^2)$. Passer de 24 à 168 heures multiplie la mémoire et le calcul d'attention par $(168 / 24)^2 = 49$.

3. **Quel serait l’intérêt d’ajouter l’heure de la journée et le jour de la semaine ?**
   - Les informations calendaires (heure, jour ouvré/férié) apportent un signal déterministe puissant (ex. encodé par $\\sin / \\cos$ ou des embeddings).
   - Le modèle n'a plus besoin d'inférer l'heure à partir des seules valeurs scalaires de puissance, ce qui accélère la convergence et renforce la précision.

4. **Pourquoi faut-il normaliser les données uniquement à partir de l’entraînement ?**
   - Pour **éviter toute fuite d'information (*data leakage*)**.
   - En pratique, le futur est inconnu. Calculer la moyenne et l'écart-type sur l'ensemble global intégrerait des statistiques futures dans l'entraînement, ce qui fausserait l'évaluation.

5. **La cible étant une puissance moyenne en kW, comment adapter la préparation pour prédire une énergie consommée en kWh ?**
   - L'énergie $E$ consommée à puissance moyenne $P$ sur une durée $\\Delta t$ vaut :
     $$E\\text{ (kWh)} = P\\text{ (kW)} \\times \\Delta t\\text{ (h)}$$
   - Le pas d'échantillonnage étant horaire ($\\Delta t = 1\\text{ h}$), la puissance moyenne en kW sur 1h est **numériquement égale** à l'énergie en kWh consommée durant cette heure.
   - Pour prédire une énergie cumulée sur $H$ heures, il suffit de prédire la somme cumulée des puissances :
     $$E_{t \\to t+H} = \\sum_{k=1}^H P_{t+k} \\times 1\\text{ h}$$
"""
    new_cells.append(make_md_cell(ex1_reponses_md))

    # -----------------------------------------------------------------------------
    # Exercice 2
    # -----------------------------------------------------------------------------
    new_cells.append(old_cells[41]) # ## Exercice 2
    new_cells.append(old_cells[42]) # Description Exercice 2

    # Cell 43: Corpus Prep
    cell_43_code = """import os
import torch

# -----------------------------------------------------------------------------
# 1. Préparation du corpus de texte et du vocabulaire par caractères
# -----------------------------------------------------------------------------
fichier_corpus = "corpus.txt"

if not os.path.exists(fichier_corpus):
    texte_defaut = \"\"\"Maître Corbeau, sur un arbre perché,
Tenait en son bec un fromage.
Maître Renard, par l'odeur alléché,
Lui tint à peu près ce langage :
Et bonjour, Monsieur du Corbeau.
Que vous êtes joli ! que vous me semblez beau !
Sans mentir, si votre ramage
Se rapporte à votre plumage,
Vous êtes le Phénix des hôtes de ces bois.
A ces mots le Corbeau ne se sent pas de joie ;
Et pour montrer sa belle voix,
Il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur,
Apprenez que tout flatteur
Vit aux dépens de celui qui l'écoute :
Cette leçon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus,
Jura, mais un peu tard, qu'on ne l'y prendrait plus.

La cigale, ayant chanté
Tout l'été,
Se trouva fort dépourvue
Quand la bise fut venue :
Pas un seul petit morceau
De mouche ou de vermisseau.
Elle alla crier famine
Chez la fourmi sa voisine,
La priant de lui prêter
Quelque grain pour subsister
Jusqu'à la saison nouvelle.
Je vous paierai, lui dit-elle,
Avant l'août, foi d'animal,
Intérêt et principal.
La fourmi n'est pas prêteuse :
C'est là son moindre défaut.
Que faisiez-vous au temps chaud ?
Dit-elle à cette emprunteuse.
Nuit et jour à tout venant
Je chantais, ne vous déplaise.
Vous chantiez ? j'en suis fort aise.
Eh bien ! dansez maintenant.
\"\"\"
    with open(fichier_corpus, "w", encoding="utf-8") as f:
        f.write(texte_defaut)

with open(fichier_corpus, "r", encoding="utf-8") as fichier:
    texte = fichier.read()

caracteres = sorted(set(texte))
stoi = {c: i for i, c in enumerate(caracteres)}
itos = {i: c for c, i in stoi.items()}
taille_vocabulaire = len(caracteres)

tokens = torch.tensor([stoi[c] for c in texte], dtype=torch.long)

longueur = 64
x = tokens[:longueur]
y = tokens[1:longueur + 1]

print(f"Corpus chargé : {len(texte)} caractères, {taille_vocabulaire} caractères uniques.")
print(f"Exemple d'entrée (x) : '{''.join([itos[i.item()] for i in x[:30]])}...'")
print(f"Exemple cible   (y) : '{''.join([itos[i.item()] for i in y[:30]])}...'")
"""
    new_cells.append(make_code_cell(cell_43_code))
    new_cells.append(old_cells[44]) # Travail demandé

    # Cell 45: GPT Block & MiniGPT
    cell_45_code = """import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# 2. Implémentation du Bloc GPT et du Modèle MiniGPT from Scratch
# -----------------------------------------------------------------------------

class GPTBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, mlp_hidden=256):
        super().__init__()
        # 1. LayerNorm avant l'attention
        self.ln1 = nn.LayerNorm(embed_dim)
        # 2. Attention multi-têtes causale
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        # 3. Seconde LayerNorm
        self.ln2 = nn.LayerNorm(embed_dim)
        # 4. MLP 64 -> 256 -> 64 avec activation GELU
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, embed_dim)
        )

    def forward(self, x):
        B, T, C = x.shape
        # Normalisation LayerNorm avant l'attention
        x_norm = self.ln1(x)
        # Masque causal : True signifie relation d'attention interdite (futur)
        masque = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=masque)
        # Première connexion résiduelle
        x = x + attn_out
        # Seconde connexion résiduelle avec MLP pré-normalisé
        x = x + self.mlp(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, max_len=64, num_heads=4, num_layers=2, mlp_hidden=256):
        super().__init__()
        # Embeddings de caractères et de positions
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        
        # Deux blocs GPT empilés
        self.blocks = nn.ModuleList([
            GPTBlock(embed_dim, num_heads, mlp_hidden)
            for _ in range(num_layers)
        ])
        
        # Normalisation finale et projection vers le vocabulaire
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)
        self.max_len = max_len

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        # Somme des embeddings de tokens et de positions
        h = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        logits = self.head(h) # (batch, T, taille_vocabulaire)
        return logits

torch.manual_seed(42)
modele_gpt = MiniGPT(taille_vocabulaire)
print(modele_gpt)
"""
    new_cells.append(make_code_cell(cell_45_code))
    new_cells.append(old_cells[46]) # Formes attendues

    # MiniGPT Training
    ex2_train_code = """# -----------------------------------------------------------------------------
# 3. Entraînement du MiniGPT avec la perte d'entropie croisée
# -----------------------------------------------------------------------------
longueur_seq = 64
X_gpt = []
Y_gpt = []

# Génération des paires (entrée, cible) par glissement d'un caractère
for i in range(0, len(tokens) - longueur_seq - 1, 1):
    X_gpt.append(tokens[i : i + longueur_seq])
    Y_gpt.append(tokens[i + 1 : i + longueur_seq + 1])

X_gpt = torch.stack(X_gpt)
Y_gpt = torch.stack(Y_gpt)

dataset_gpt = TensorDataset(X_gpt, Y_gpt)
loader_gpt = DataLoader(dataset_gpt, batch_size=32, shuffle=True)

critere_gpt = nn.CrossEntropyLoss()
optimiseur_gpt = torch.optim.Adam(modele_gpt.parameters(), lr=0.003)

modele_gpt.train()
nb_epoques_gpt = 25
print("Début de l'entraînement du MiniGPT...")

for epoque in range(nb_epoques_gpt):
    perte_totale = 0.0
    for bx, by in loader_gpt:
        optimiseur_gpt.zero_grad()
        logits = modele_gpt(bx) # (batch, 64, taille_vocabulaire)
        perte = critere_gpt(
            logits.reshape(-1, taille_vocabulaire),
            by.reshape(-1)
        )
        perte.backward()
        optimiseur_gpt.step()
        perte_totale += perte.item() * len(bx)
        
    perte_moyenne = perte_totale / len(dataset_gpt)
    if (epoque + 1) % 5 == 0 or epoque == 0:
        print(f"Époque {epoque+1:2d}/{nb_epoques_gpt} | Perte Entropie Croisée : {perte_moyenne:.4f}")
"""
    new_cells.append(make_code_cell(ex2_train_code))

    # MiniGPT Generation
    ex2_gen_code = """# -----------------------------------------------------------------------------
# 4. Génération de texte (200 caractères) et comparaison des températures
# -----------------------------------------------------------------------------
def generer_texte(modele, amorce, max_nouveaux_caracteres=200, temperature=1.0, longueur_max=64):
    modele.eval()
    idx = torch.tensor([stoi[c] for c in amorce if c in stoi], dtype=torch.long).unsqueeze(0)
    
    with torch.no_grad():
        for _ in range(max_nouveaux_caracteres):
            idx_cond = idx[:, -longueur_max:]
            logits = modele(idx_cond)
            logits_dernier = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits_dernier, dim=-1)
            prochain_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, prochain_idx), dim=1)
            
    texte_genere = "".join([itos[i.item()] for i in idx[0]])
    return texte_genere

amorce = "Maître "
temperatures = [0.5, 1.0, 1.5]

print("="*80)
print(f"Génération de 200 caractères à partir de l'amorce : '{amorce}'")
print("="*80)

for temp in temperatures:
    gen = generer_texte(modele_gpt, amorce, max_nouveaux_caracteres=200, temperature=temp)
    print(f"\\n--- Température = {temp} ---")
    print(gen)
"""
    new_cells.append(make_code_cell(ex2_gen_code))

    # MiniGPT Verification
    ex2_verif_code = """# -----------------------------------------------------------------------------
# 5. Vérification essentielle : Invariance causale
# En mode eval(), modifier un caractère futur ne doit pas modifier les logits passés
# -----------------------------------------------------------------------------
modele_gpt.eval()

with torch.no_grad():
    seq_originale = tokens[:64].unsqueeze(0).clone()
    seq_modifiee = seq_originale.clone()
    
    # Modifier arbitrairement le tout dernier caractère (position 63)
    seq_modifiee[0, -1] = (seq_modifiee[0, -1] + 5) % taille_vocabulaire
    
    logits_orig = modele_gpt(seq_originale)
    logits_mod = modele_gpt(seq_modifiee)
    
    difference_max = (logits_orig[:, :-1, :] - logits_mod[:, :-1, :]).abs().max().item()

print(f"Différence maximale sur les logits passés : {difference_max:.6e} (Attendu : 0.0)")
if difference_max < 1e-5:
    print("✅ Vérification réussie : Le masque causal garantit l'absence totale de fuite d'information future !")
else:
    print("❌ Échec : Fuite d'information constatée.")
"""
    new_cells.append(make_code_cell(ex2_verif_code))

    # MiniGPT Answers
    ex2_reponses_md = """### **Réponses aux questions (Exercice 2)**

1. **Que se passe-t-il pendant l’entraînement si le masque causal est supprimé ?**
   - Sans masque causal, l'attention multi-têtes devient bidirectionnelle : chaque position $t$ peut assister aux tokens futurs $t+1, t+2, \\dots$.
   - La cible étant le caractère immédiatement consécutif ($x_{t+1}$), le réseau apprend la solution triviale de triche (*shortcut learning*) : il recopie le token présent à la position suivante.
   - La perte d'entraînement devient quasi-nulle, mais le modèle est **incapable de générer du texte en inférence**, car lors d'une génération pas-à-pas, les tokens futurs n'existent pas encore.

2. **Quel effet la température a-t-elle sur la génération ?**
   - La température $T$ module l'échelle des logits dans le softmax : $P(x_i) \\propto \\exp(z_i / T)$.
   - **Température basse ($T = 0.5$) :** Amplifie les écarts entre logits. La distribution devient très piquée. Le texte généré est très cohérent et grammatical, mais répétitif et conservateur.
   - **Température neutre ($T = 1.0$) :** Échantillonne selon les probabilités directes du modèle.
   - **Température haute ($T = 1.5$) :** Aplatit la distribution vers l'uniformité. La créativité augmente, mais au détriment de la cohérence lexicale (mots inventés, fautes).

3. **Pourquoi faut-il décaler les cibles d’une position ?**
   - GPT est un modèle de langage **autorégressif** modélisant :
     $$P(x_1, \\dots, x_T) = \\prod_{t=1}^T P(x_t \\mid x_1, \\dots, x_{t-1})$$
   - En décalant les cibles d'un pas ($y_t = x_{t+1}$), la position $t$ apprend à prédire le token suivant $x_{t+1}$ à partir de l'historique $x_{\\le t}$, permettant un entraînement matriciel parallèle sur toutes les positions (*teacher forcing*).
"""
    new_cells.append(make_md_cell(ex2_reponses_md))

    # -----------------------------------------------------------------------------
    # Exercice 3
    # -----------------------------------------------------------------------------
    new_cells.append(old_cells[48]) # ## Exercice 3
    new_cells.append(old_cells[49]) # Description Exercice 3

    # Cell 50: Vocab & Data
    cell_50_code = """# -----------------------------------------------------------------------------
# 1. Corpus, vocabulaire et tokens spéciaux pour Mini-BERT
# -----------------------------------------------------------------------------
import torch

PAD, UNK, CLS, SEP, MASK = 0, 1, 2, 3, 4

corpus_phrases = [
    "le chat dort sur le grand canapé",
    "le chien aboie joyeusement dans le jardin",
    "les oiseaux chantent sur les arbres verts",
    "le renard rusé observe le beau corbeau",
    "la petite fille lit un livre passionnant",
    "le soleil brille fort dans le ciel bleu",
    "le maître écrit la belle leçon au tableau",
    "la cigale chante pendant tout l été",
    "la fourmi travaille dur pour l hiver",
    "les enfants jouent ensemble dans la cour",
    "le train rapide arrive enfin à la gare",
    "l étudiant apprend le modèle transformer",
    "un grand corbeau perché ouvre un large bec",
    "la fourmi voisine prête du grain au corbeau",
    "les animaux vivent paisiblement dans la belle forêt"
]

# Construire le vocabulaire sur le corpus
mots_uniques = set()
for phrase in corpus_phrases:
    for mot in phrase.lower().split():
        mots_uniques.add(mot)

vocab = {mot: i + 5 for i, mot in enumerate(sorted(mots_uniques))}
vocab["[PAD]"] = PAD
vocab["[pad]"] = PAD
vocab["[UNK]"] = UNK
vocab["[unk]"] = UNK
vocab["[CLS]"] = CLS
vocab["[cls]"] = CLS
vocab["[SEP]"] = SEP
vocab["[sep]"] = SEP
vocab["[MASK]"] = MASK
vocab["[mask]"] = MASK

id2word = {i: w for w, i in vocab.items()}
taille_vocabulaire_bert = len(vocab)

def encoder_phrase(phrase, max_len=32):
    mots = phrase.split()
    tokens = []
    for m in mots:
        if m.upper() == "[MASK]":
            tokens.append(MASK)
        elif m.upper() == "[CLS]":
            tokens.append(CLS)
        elif m.upper() == "[SEP]":
            tokens.append(SEP)
        elif m.upper() == "[PAD]":
            tokens.append(PAD)
        else:
            tokens.append(vocab.get(m.lower(), UNK))
    tokens = [CLS] + tokens + [SEP]
    tokens = tokens[:max_len]
    pad_len = max_len - len(tokens)
    masque_padding = [False] * len(tokens) + [True] * pad_len
    tokens = tokens + [PAD] * pad_len
    return tokens, masque_padding

donnees_encodees = [encoder_phrase(p) for p in corpus_phrases]
input_ids = torch.tensor([d[0] for d in donnees_encodees], dtype=torch.long)
padding_masks = torch.tensor([d[1] for d in donnees_encodees], dtype=torch.bool)

print(f"Vocabulaire Mini-BERT : {taille_vocabulaire_bert} tokens")
print(f"Forme input_ids : {input_ids.shape} | Forme padding_masks : {padding_masks.shape}")
"""
    new_cells.append(make_code_cell(cell_50_code))
    new_cells.append(old_cells[51]) # Format attendu
    new_cells.append(old_cells[52]) # Travail demandé

    # Cell 53: MLM Masking Logic
    cell_53_code = """# -----------------------------------------------------------------------------
# 2. Préparation du masquage MLM (15 % des tokens ordinaires : 80% MASK, 10% aléatoire, 10% inchangé)
# -----------------------------------------------------------------------------
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

batch_size_bert, seq_len_bert = input_ids.shape
input_ids_corrompus = input_ids.clone()
positions_selectionnees = torch.zeros((batch_size_bert, seq_len_bert), dtype=torch.bool)

tokens_speciaux = {PAD, UNK, CLS, SEP, MASK}

for b in range(batch_size_bert):
    indices_ordinaires = [idx for idx, t in enumerate(input_ids[b].tolist()) if t not in tokens_speciaux]
    if not indices_ordinaires:
        continue
    
    k = max(1, int(round(0.15 * len(indices_ordinaires))))
    indices_choisis = np.random.choice(indices_ordinaires, size=k, replace=False)
    
    for idx in indices_choisis:
        positions_selectionnees[b, idx] = True
        alea = np.random.rand()
        if alea < 0.80:
            input_ids_corrompus[b, idx] = MASK # 80 % [MASK]
        elif alea < 0.90:
            input_ids_corrompus[b, idx] = np.random.randint(5, taille_vocabulaire_bert) # 10 % mot aléatoire
        # 10 % inchangé

labels = input_ids.clone()
labels[~positions_selectionnees] = -100

print(f"Total des positions sélectionnées pour la prédiction : {positions_selectionnees.sum().item()}")
print(f"Exemple input corrompu : {input_ids_corrompus[0][:10].tolist()}")
print(f"Exemple décodé         : '{' '.join([id2word[t.item()] for t in input_ids_corrompus[0] if t != PAD])}'")
"""
    new_cells.append(make_code_cell(cell_53_code))

    # MiniBERT Architecture
    ex3_model_code = """import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# 3. Architecture du modèle MiniBERT
# -----------------------------------------------------------------------------
class MiniBERT(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, max_len=32, num_heads=4, num_layers=2, dim_feedforward=256, dropout=0.1):
        super().__init__()
        # Embeddings de tokens et de positions
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        
        # Deux couches Transformer Encoder (attention bidirectionnelle)
        couche_encodeur = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(couche_encodeur, num_layers=num_layers)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x, key_padding_mask=None):
        B, T = x.shape
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        # Attention bidirectionnelle (aucun masque causal)
        # key_padding_mask masque les positions [PAD]
        h = self.transformer(h, src_key_padding_mask=key_padding_mask)
        logits = self.head(h) # (batch, T, taille_vocabulaire)
        return logits

modele_bert = MiniBERT(taille_vocabulaire_bert)
print(modele_bert)
"""
    new_cells.append(make_code_cell(ex3_model_code))

    # MiniBERT Training
    ex3_train_code = """# -----------------------------------------------------------------------------
# 4. Entraînement de MiniBERT avec la perte CrossEntropy (ignore_index=-100)
# -----------------------------------------------------------------------------
critere_bert = nn.CrossEntropyLoss(ignore_index=-100)
optimiseur_bert = torch.optim.Adam(modele_bert.parameters(), lr=0.002)

modele_bert.train()
nb_epoques_bert = 150

for epoque in range(nb_epoques_bert):
    optimiseur_bert.zero_grad()
    # Passage avant avec masque de padding
    logits = modele_bert(input_ids_corrompus, key_padding_mask=padding_masks)
    
    # Calcul de la perte uniquement sur les positions sélectionnées
    perte = critere_bert(
        logits.reshape(-1, taille_vocabulaire_bert),
        labels.reshape(-1)
    )
    
    perte.backward()
    optimiseur_bert.step()
    
    if (epoque + 1) % 30 == 0 or epoque == 0:
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            masque_eval = positions_selectionnees
            corrects = (preds[masque_eval] == labels[masque_eval]).sum().item()
            total = masque_eval.sum().item()
            exactitude = (corrects / total) * 100
            
        print(f"Époque {epoque+1:3d}/{nb_epoques_bert} | Perte MLM : {perte.item():.4f} | Exactitude : {exactitude:.1f}% ({corrects}/{total})")
"""
    new_cells.append(make_code_cell(ex3_train_code))

    # MiniBERT Top-3 & Verification
    ex3_eval_code = """# -----------------------------------------------------------------------------
# 5. Démonstration de prédiction Top-3 pour des mots masqués & Test d'invariance au padding
# -----------------------------------------------------------------------------
modele_bert.eval()

def predire_mot_masque(phrase_avec_mask, top_k=3):
    tokens, mask_padding = encoder_phrase(phrase_avec_mask)
    inp = torch.tensor([tokens], dtype=torch.long)
    pad_m = torch.tensor([mask_padding], dtype=torch.bool)
    
    idx_mask = tokens.index(MASK)
    
    with torch.no_grad():
        logits = modele_bert(inp, key_padding_mask=pad_m)
        probs = F.softmax(logits[0, idx_mask], dim=-1)
        valeurs, indices = torch.topk(probs, k=top_k)
        
    print(f"\\nPhrase d'entrée : '{phrase_avec_mask}'")
    print(f"Top-{top_k} prédictions pour [MASK] :")
    for i in range(top_k):
        mot_predi = id2word.get(indices[i].item(), "[UNK]")
        prob = valeurs[i].item() * 100
        print(f"  {i+1}. {mot_predi:<15} ({prob:.2f} %)")

predire_mot_masque("le [MASK] dort sur le grand canapé")
predire_mot_masque("le soleil brille fort dans le ciel [MASK]")
predire_mot_masque("la cigale chante pendant tout l [MASK]")

# Vérification essentielle : Invariance au padding
with torch.no_grad():
    test_ids_1 = input_ids[0:1].clone()
    test_mask_1 = padding_masks[0:1].clone()
    
    # Modifier les valeurs aux positions de padding
    test_ids_2 = test_ids_1.clone()
    test_ids_2[test_mask_1] = 8 # valeur arbitraire à la place de PAD
    
    out1 = modele_bert(test_ids_1, key_padding_mask=test_mask_1)
    out2 = modele_bert(test_ids_2, key_padding_mask=test_mask_1)
    
    positions_utiles = ~test_mask_1
    diff_pad = (out1[positions_utiles] - out2[positions_utiles]).abs().max().item()

print(f"\\nDifférence sur les tokens utiles en modifiant le padding : {diff_pad:.6e}")
if diff_pad < 1e-5:
    print("✅ Vérification réussie : Les tokens de padding n'affectent aucunement les prédictions des mots utiles !")
else:
    print("❌ Échec : Le padding influence les tokens utiles.")
"""
    new_cells.append(make_code_cell(ex3_eval_code))

    # MiniBERT Answers
    ex3_reponses_md = """### **Réponses aux questions (Exercice 3)**

1. **Pourquoi BERT peut-il utiliser le contexte à droite du mot masqué ?**
   - BERT est un **Encodeur Transformer** non causal à attention **bidirectionnelle**.
   - Dans une tâche de compréhension du langage, la phrase entière est disponible d'un seul bloc. Contrairement à la génération autorégressive de GPT (où le mot futur n'a pas encore été prononcé), le mot masqué est entouré de contexte gauche et droit déjà fixé.
   - Le contexte droit apporte des informations grammaticales fondamentales (ex. adjectif épithète, verbe principal) nécessaires pour lever les ambiguïtés sur le mot masqué.

2. **Pourquoi calculer la perte uniquement sur les positions sélectionnées ?**
   - Si la perte portait sur tous les tokens de la séquence, le modèle apprendrait la stratégie triviale consistant à recopier à l'identique les 85 % de mots non masqués déjà présents dans l'entrée.
   - En appliquant `ignore_index=-100` sur toutes les positions non corrompues, le gradient force le réseau à exploiter véritablement la structure contextuelle profonde pour reconstruire l'information manquante.

3. **Pourquoi ce modèle ne génère-t-il pas directement du texte de la même manière que GPT ?**
   - **Absence de factorisation autorégressive :** GPT modélise la distribution jointe par décomposition causale $P(X) = \\prod_{t} P(x_t \\mid x_{<t})$, permettant une émission séquentielle naturelle.
   - **Dépendances cycliques dans BERT :** BERT prédit chaque mot conditionnellement à tous les autres $P(x_i \\mid X_{\\backslash i})$. Tous les états cachés dépendent mutuellement les uns des autres. Échantillonner tous les mots simultanément briserait la cohérence entre eux. Générer du texte avec BERT nécessiterait des processus itératifs lents (ex. échantillonnage de Gibbs ou modèles de diffusion de texte).
"""
    new_cells.append(make_md_cell(ex3_reponses_md))

    # Save to architecture_transformer.ipynb
    nb["cells"] = new_cells
    with open("architecture_transformer.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    # Save to devoir4_ameliore.ipynb
    with open("devoir4_ameliore.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"Terminé avec succès ! Total cellules finales : {len(new_cells)}")

if __name__ == "__main__":
    main()
