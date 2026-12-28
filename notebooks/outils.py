# petites fonctions communes à tous les notebooks
import os, gc, json, shutil, time
import numpy as np
import polars as pl

pl.Config.set_tbl_rows(20)

# où sont les CSV de Kaggle, et où on écrit les fichiers intermédiaires (environ 30 Go)
DONNEES = os.environ.get("DONNEES", "../data")
TRAVAIL = os.environ.get("TRAVAIL", "travail")
os.makedirs(f"{TRAVAIL}/brut", exist_ok=True)

CATS = ["category_l1", "category_l2", "category_l3", "brand", "size", "shipping_method", "condition"]
IDS = ["user_id", "session_id", "item_id", "sequence_id"]


# lit la table principale (une ligne par annonce vue)
def charger(cols=None):
    return pl.read_parquet(f"{TRAVAIL}/all.parquet", columns=cols)


# enregistre une famille de features, dans le même ordre de lignes que la table principale
def sauver(df, famille):
    df = df.with_columns([pl.col(c).cast(pl.Float32) for c in df.columns if df[c].dtype != pl.Float32])
    df.write_parquet(f"{TRAVAIL}/f_{famille}.parquet")
    print(famille, df.shape, flush=True)


# pli de chaque ligne : 0 à 9 = label visible, -1 = validation, -2 = test
def plis(mode):
    return pl.read_parquet(f"{TRAVAIL}/split_{mode}.parquet")["fold"]


# noms des colonnes d'une famille
def noms(famille):
    return list(pl.read_parquet_schema(f"{TRAVAIL}/f_{famille}.parquet"))


# une seule colonne d'une famille
def colonne(famille, c):
    return pl.read_parquet(f"{TRAVAIL}/f_{famille}.parquet", columns=[c])[c]


# test de fuite sur 2 % des utilisateurs : on inverse des labels et on regarde si les features bougent
# type "ligne" : la feature lit tous les labels sauf celui de la ligne
# type "pli" : la feature ne lit aucun label du pli de la ligne
# nombre : ne changer que quelques lignes, quand la feature passe par les habitudes des autres utilisateurs
def test_de_fuite(calculer, familles, type_, besoin=(), nombre=None, graine=0):
    global TRAVAIL
    vrai = TRAVAIL
    d = charger()
    garde = d["user_id"].hash(3) % 50 == 0
    fold = plis("val").filter(garde)
    f = fold.to_numpy()
    d = d.filter(garde).with_columns(rid=pl.int_range(pl.len(), dtype=pl.UInt32))
    label = d["label"].fill_null(0).to_numpy().astype(np.int8)
    petit = f"{vrai}/petit"
    shutil.rmtree(petit, ignore_errors=True)
    os.makedirs(petit)
    for x in besoin:
        pl.scan_parquet(f"{vrai}/f_{x}.parquet").filter(pl.lit(garde)).collect().write_parquet(f"{petit}/f_{x}.parquet")
    fold.to_frame("fold").write_parquet(f"{petit}/split_val.parquet")

    def lancer(l):
        d.with_columns(label=pl.Series(l)).write_parquet(f"{petit}/all.parquet")
        calculer("val")
        return np.hstack([pl.read_parquet(f"{petit}/f_{x}_val.parquet").to_numpy() for x in familles])

    try:
        TRAVAIL = petit
        avant = lancer(label)
        # 1) on inverse tous les labels cachés : rien ne doit changer
        l = label.copy()
        l[f < 0] = 1 - l[f < 0]
        cache = ~np.isclose(avant, lancer(l), equal_nan=True, atol=1e-4, rtol=1e-4)
        # 2) on change le label de certaines lignes : leurs propres features ne doivent pas changer
        l = label.copy()
        if type_ == "ligne":
            q = d.with_columns(f=fold, h=pl.col("rid").hash(1)).filter(pl.col("f") >= 0)
            lignes = q.sort("h").unique("user_id", keep="first", maintain_order=True)["rid"].to_numpy()
            l[lignes] = 1 - l[lignes]
        elif nombre:
            lignes = np.random.default_rng(graine).choice(np.where(f == 0)[0], nombre, replace=False)
            l[lignes] = 1 - l[lignes]
        else:
            lignes = np.where(f == 0)[0]
            l[lignes] = np.random.default_rng(0).permutation(l[lignes])
        propre = ~np.isclose(avant, lancer(l), equal_nan=True, atol=1e-3, rtol=1e-3)
    finally:
        TRAVAIL = vrai
        shutil.rmtree(petit, ignore_errors=True)
    print("labels cachés inversés, valeurs changées :", int(cache.sum()))
    print("label de la ligne changé, valeurs changées sur elle-même :", int(propre[lignes].sum()), "| ailleurs :", int(propre.sum()))
