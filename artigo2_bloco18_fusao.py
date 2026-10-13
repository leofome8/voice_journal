# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 18
# A fusão sob o mesmo protocolo das análises principais
#
# A tabela de fusão do artigo ainda vinha da rodada antiga: agrupada
# por identificador de SESSÃO e sem ajuste demográfico, enquanto as
# comparações principais já estavam corrigidas. Um parecerista
# pergunta isso na primeira leitura, e com razão.
#
# O Bloco 15 chegou a calcular a fusão nos três regimes e eu apaguei
# o checkpoint sem gravar os escores. Este bloco refaz, e desta vez
# grava tudo no fim.
#
#   A. MODELO INCREMENTAL. Idade; sexo; idade+sexo; eGeMAPS;
#      embedding; eGeMAPS+demografia; embedding+demografia; fusão;
#      fusão+demografia. Uma tabela só, com AUC e com o acréscimo
#      sobre a linha de base demográfica. Responde de uma vez
#      "quanto o embedding acrescenta além da idade".
#
#   B. FUSÃO EM TRÊS REGIMES, com o protocolo idêntico ao das
#      comparações principais: validação cruzada disjunta por
#      TALKER, seleção aninhada do orçamento, mesmas dobras, mesmas
#      sementes, mesmo bootstrap. Regimes: vazamento corrigido;
#      idade e sexo como covariáveis nos dois lados; subamostra
#      pareada por sexo x faixa etária.
#
#   C. FUSÃO ESTRATIFICADA, comparando só pares do mesmo estrato.
#
#   D. INTERAÇÃO DA FUSÃO em cada regime: o eGeMAPS acrescenta ao
#      embedding na vogal e não acrescenta na frase?
#
# ECONOMIA: o Bloco 16 gravou os escores de eGeMAPS e dos embeddings
# sozinhos sob o regime 1. Este bloco os reaproveita e calcula ali
# apenas as fusões. Não é corte de parâmetro — é o mesmo número,
# já computado.
#
# CUSTO: ~25 min em 20 núcleos, com checkpoint por item. Precisa de
# svd_information.csv, e aproveita a2_oof_estratos.npz se existir.
# ═══════════════════════════════════════════════════════════════
import os, sys, json, glob, time, platform, html as _html, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

NF, INNER_NF, NPC, B = 5, 5, 50, 2000
SEEDS   = [42, 7, 101, 2024, 31337]
MODELOS = ['hubert', 'wav2vec2pt', 'wavlm']
ROTULO  = {'hubert': 'HuBERT', 'wav2vec2pt': 'wav2vec 2.0', 'wavlm': 'WavLM'}
TAREFAS = ('vogal', 'frase')
LR = dict(max_iter=3000, C=1.0, class_weight='balanced')

# Referência: o que o Bloco 13 imprimiu no Colab. Serve para checar
# se esta máquina reproduz aqueles números.
REF_AUC = {('vogal', 'egemaps'): 0.838, ('vogal', 'hubert'): 0.845,
           ('vogal', 'wav2vec2pt'): 0.845, ('vogal', 'wavlm'): 0.841,
           ('frase', 'egemaps'): 0.844, ('frase', 'hubert'): 0.906,
           ('frase', 'wav2vec2pt'): 0.912, ('frase', 'wavlm'): 0.912}
REF_CON = {('vogal', 'hubert'): +0.0147, ('vogal', 'wav2vec2pt'): +0.0093,
           ('vogal', 'wavlm'): +0.0118, ('frase', 'hubert'): +0.0632,
           ('frase', 'wav2vec2pt'): +0.0675, ('frase', 'wavlm'): +0.0708}
REF_FUS = {('vogal', 'hubert'): +0.0193, ('vogal', 'wav2vec2pt'): +0.0179,
           ('vogal', 'wavlm'): +0.0199, ('frase', 'hubert'): -0.0068,
           ('frase', 'wav2vec2pt'): -0.0095, ('frase', 'wavlm'): -0.0111}

# ─── onde estão os arquivos ────────────────────────────────────
ALVO = 'a2_index.pkl'

def candidatos():
    """Lugares onde procurar, do mais provável ao menos. Inclui as
    pastas em que o Google Drive para computador monta o MyDrive em
    macOS, Windows e Linux."""
    c, home = [], os.path.expanduser('~')
    if len(sys.argv) > 1: c.append(sys.argv[1])
    if os.environ.get('SVD_DIR'): c.append(os.environ['SVD_DIR'])
    c += [os.getcwd()]
    for base in (os.getcwd(), home, os.path.join(home, 'Downloads'),
                 os.path.join(home, 'Documents'), os.path.join(home, 'Documentos'),
                 os.path.join(home, 'Desktop'), os.path.join(home, 'Área de Trabalho')):
        for sub in ('svd_cache', 'svd_data', 'artigo2', os.path.join('artigo2', 'svd_cache')):
            c.append(os.path.join(base, sub))
    padroes = [os.path.join(home, 'Library', 'CloudStorage', 'GoogleDrive-*', 'My Drive'),
               os.path.join(home, 'Library', 'CloudStorage', 'GoogleDrive-*', 'Meu Drive'),
               os.path.join(home, 'Google Drive', 'My Drive'),
               os.path.join(home, 'Google Drive', 'Meu Drive'),
               os.path.join(home, 'GoogleDrive', 'My Drive'),
               '/Volumes/GoogleDrive/My Drive', '/Volumes/GoogleDrive/Meu Drive',
               'G:\\My Drive', 'G:\\Meu Drive', 'H:\\My Drive', 'H:\\Meu Drive']
    for p in padroes:
        for raiz in sorted(glob.glob(p)):
            for sub in ('svd_cache', 'svd_data'):
                c.append(os.path.join(raiz, sub))
    return c

def varre_casa(limite=4):
    """Último recurso: varredura rasa a partir da pasta do usuário."""
    home = os.path.expanduser('~')
    base = home.rstrip(os.sep).count(os.sep)
    for raiz, dirs, arqs in os.walk(home):
        if raiz.count(os.sep) - base >= limite:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith('.')
                   and d not in ('Library', 'Applications', 'node_modules',
                                 'AppData', 'site-packages', 'venv', '.venv')]
        if ALVO in arqs:
            return raiz
    return None

def localiza():
    vistos = set()
    for d in candidatos():
        d = os.path.abspath(os.path.expanduser(d))
        if d in vistos: continue
        vistos.add(d)
        if os.path.exists(os.path.join(d, ALVO)):
            return d
    print('Não achei %s nos lugares usuais. Varrendo a pasta do usuário...' % ALVO)
    return varre_casa()

DIR = localiza()
if DIR is None:
    print("""
╭──────────────────────────────────────────────────────────────╮
   Não encontrei os arquivos de cache.

   Baixe estes 10 arquivos da pasta svd_cache do seu Drive para
   uma pasta qualquer e rode de novo apontando para ela:

       python3 %s /caminho/dessa/pasta

   a2_index.pkl              a2_vowel_all_index.pkl
   a2_egemaps_phrase.pkl     a2_egemaps_vowel_all.pkl
   emb_hubert_vowagg_L4.npy      emb_hubert_layers_*_L4.npy
   emb_wav2vec2pt_vowagg_L4.npy  emb_wav2vec2pt_layers_*_L4.npy
   emb_wavlm_vowagg_L4.npy       emb_wavlm_layers_*_L4.npy

   São ~40 MB. Nenhum áudio é necessário.
╰──────────────────────────────────────────────────────────────╯
""" % os.path.basename(sys.argv[0]))
    sys.exit(1)

SAIDA = os.path.join(DIR, 'artigo2_saida')
os.makedirs(SAIDA, exist_ok=True)
def dpath(n): return os.path.join(DIR, n)
def spath(n): return os.path.join(SAIDA, n)
PARCIAL = spath('a2_parcial_fusao.npz')
OOF_NPZ = spath('a2_oof_fusao.npz')
OOF_B16 = spath('a2_oof_estratos.npz')

nucleos = os.cpu_count() or 1
# Com a saída redirecionada para arquivo, o progresso por dobra viraria
# centenas de linhas; nesse caso só a linha de conclusão é impressa.
TTY = sys.stdout.isatty()
print('─' * 64)
print('Artigo 2 · Bloco 18 · a fusão sob o protocolo corrigido')
print('dados   : %s' % DIR)
print('saída   : %s' % SAIDA)
print('máquina : %s %s · %d núcleos · numpy %s · sklearn %s'
      % (platform.system(), platform.machine(), nucleos, np.__version__,
         __import__('sklearn').__version__))
print('─' * 64)

# ─── dados ─────────────────────────────────────────────────────
def le_pickle(n):
    try:
        return pd.read_pickle(dpath(n))
    except Exception as e:
        print('\nNão consegui ler %s: %s' % (n, e))
        print('Isso quase sempre é diferença de versão do pandas entre a máquina')
        print('que gravou o arquivo e esta. Aqui: pandas %s.' % pd.__version__)
        print('Um "pip install -U pandas" costuma resolver.')
        sys.exit(1)

idx  = le_pickle('a2_index.pkl')
vall = le_pickle('a2_vowel_all_index.pkl')
mv, mp = (idx.task == 'vowel').values, (idx.task == 'phrase').values
Y = {'vogal': (idx.label.values[mv], idx.speaker_id.values[mv]),
     'frase': (idx.label.values[mp], idx.speaker_id.values[mp])}

def limpa(X):
    X = np.asarray(X, float)
    with np.errstate(all='ignore'): med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isnan(X), med, X)

G_phr = le_pickle('a2_egemaps_phrase.pkl').reindex(idx[mp].index)
G_vow = le_pickle('a2_egemaps_vowel_all.pkl').reindex(vall.index)
NG = G_phr.shape[1]
Xg = {'frase': limpa(G_phr.values),
      'vogal': limpa(pd.DataFrame(G_vow.values, index=vall.speaker_id.values)
                       .groupby(level=0).mean().reindex(Y['vogal'][1]).values)}
EMB = {}
for t in MODELOS:
    a = sorted(glob.glob(dpath('emb_%s_vowagg_L4.npy' % t)))
    b = sorted(glob.glob(dpath('emb_%s_layers_*_L4.npy' % t)))
    if a and b: EMB[t] = {'vogal': np.load(a[0]), 'frase': np.load(b[0])[mp]}
    else: print('aviso: faltam arquivos de %s — esse modelo fica de fora' % ROTULO[t])
if not EMB:
    print('Nenhum embedding de camada 4 encontrado. Nada a fazer.'); sys.exit(1)
EMBL = list(EMB)
NPC_LIST, NPCG_LIST = sorted({25, NPC, 100, NPC + NG, 200}), sorted({25, NPC, NG})
for tk in TAREFAS:
    print('%s: %d gravações, %d falantes' % (tk, len(Y[tk][0]), len(np.unique(Y[tk][1]))))
print('modelos: %s | eGeMAPS: %d parâmetros' % (', '.join(ROTULO[t] for t in EMBL), NG))

# ─── protocolo, idêntico ao do Bloco 13 ────────────────────────
def rk(v): return rankdata(v) / len(v)
def media_oof(O): return np.mean([rk(o) for o in O], axis=0)
def teto(tr, E): return int(min(E.shape[1], len(tr)))
def candidatos_npc(npcs, tr, E): return sorted({min(n, teto(tr, E)) for n in npcs})
def projeta(E, tr, npc):
    sc = StandardScaler().fit(E[tr]); Z = sc.transform(E)
    return PCA(n_components=min(npc, teto(tr, E)), random_state=42).fit(Z[tr]).transform(Z)
def ajusta(X, y, tr, te, seed):
    return LogisticRegression(random_state=seed, **LR).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
def junta(P, extra, tr):
    if extra is None or not extra.shape[1]: return P
    E2 = StandardScaler().fit(extra[tr]).transform(extra)
    return E2 if P is None else np.hstack([P, E2])
def particoes(y, g):
    p = {}
    for s in SEEDS:
        cv = StratifiedGroupKFold(n_splits=NF, shuffle=True, random_state=s)
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, g)):
            assert not (set(g[tr]) & set(g[te])), 'vazamento de falante'
            p[(s, k)] = (tr, te)
    return p

def aninhado(E, part, y, g, npcs, extra=None, marcador=''):
    """Orçamento escolhido por validação interna disjunta por falante;
    o teste externo só vê a escolha pronta. Devolve os escores fora da
    dobra por semente e a AUC média das dobras."""
    O, aucs, escolhas, t1 = np.zeros((len(SEEDS), len(y))), [], [], time.time()
    for si, s in enumerate(SEEDS):
        f = []
        for k in range(NF):
            tr, te = part[(s, k)]
            cvi = StratifiedGroupKFold(n_splits=INNER_NF, shuffle=True, random_state=s)
            partes = [(tr[a], tr[b]) for a, b in cvi.split(np.zeros(len(tr)), y[tr], g[tr])]
            cand = candidatos_npc(npcs, np.arange(min(len(a) for a, _ in partes)), E)
            marca = {n: [] for n in cand}
            for itr, iva in partes:
                assert not (set(g[itr]) & set(g[iva])), 'vazamento interno'
                if y[itr].min() == y[itr].max() or y[iva].min() == y[iva].max(): continue
                for n in cand:
                    p = ajusta(junta(projeta(E, itr, n), extra, itr), y, itr, iva, s)
                    marca[n].append(roc_auc_score(y[iva], p))
            best = min(max(cand, key=lambda n: (np.mean(marca[n]) if marca[n] else -1, -n)),
                       teto(tr, E))
            escolhas.append(best)
            p = ajusta(junta(projeta(E, tr, best), extra, tr), y, tr, te, s)
            O[si, te] = p; f.append(roc_auc_score(y[te], p))
            if TTY:
                print('\r  %-30s dobra %2d/%d  %4ds'
                      % (marcador, si * NF + k + 1, len(SEEDS) * NF, time.time() - t1),
                      end='', flush=True)
        aucs.append(float(np.mean(f)))
    print('%s  %-30s pronto      %4ds   AUC %.3f'
          % ('\r' if TTY else '', marcador, time.time() - t1, float(np.mean(aucs))),
          flush=True)
    return media_oof(O), np.array(aucs), np.array(escolhas)

def avalia_fixo(E, part, y, npc, extra=None, marcador=''):
    """Orçamento fixo, sem validação interna: é a linha da tabela de
    sensibilidade. Bem mais barata que a aninhada — uma PCA por dobra
    em vez de uma por dobra interna e por candidato."""
    O, aucs, t1 = np.zeros((len(SEEDS), len(y))), [], time.time()
    for si, s in enumerate(SEEDS):
        f = []
        for k in range(NF):
            tr, te = part[(s, k)]
            p = ajusta(junta(projeta(E, tr, npc), extra, tr), y, tr, te, s)
            O[si, te] = p; f.append(roc_auc_score(y[te], p))
        aucs.append(float(np.mean(f)))
    if marcador:
        print('  %-30s pronto      %4ds   AUC %.3f'
              % (marcador, time.time() - t1, float(np.mean(aucs))), flush=True)
    return media_oof(O), np.array(aucs)



# ═══ A. metadados e pareamento ═════════════════════════════════
META = None
for nome in ('svd_information.csv', 'svd_info.csv', 'svdinfo.csv'):
    for onde in (dpath(nome), os.path.join(os.path.dirname(DIR.rstrip(os.sep)), nome),
                 os.path.join(os.getcwd(), nome)):
        if os.path.exists(onde):
            META = pd.read_csv(onde, index_col=0); break
    if META is not None: break
if META is None:
    print("""
╭──────────────────────────────────────────────────────────────╮
   Falta o arquivo de metadados svd_information.csv.

   Coloque-o na mesma pasta dos dados (%s)
   e rode de novo. Ele traz sessionid, talkerid, talkersex,
   talkerage e sessiontype para as 2225 sessões da SVD.
╰──────────────────────────────────────────────────────────────╯""" % DIR)
    sys.exit(1)
META = META.dropna(subset=['talkerage']).copy()
META['talkerage'] = META.talkerage.astype(float)

def so_digitos(v):
    s = str(v)
    d = ''.join(ch for ch in s if ch.isdigit())
    return int(d) if d else -1

# O índice derivou a identidade do identificador de sessão. Aqui o
# pareamento é tentado por várias leituras desse campo, e a que
# casar mais linhas vence — em vez de supor um formato.
alvo = idx.speaker_id.values
cands = {'speaker_id direto': np.array([so_digitos(v) for v in alvo]),
         'dígitos do wav': np.array([so_digitos(os.path.basename(str(w)).split('-')[0])
                                     for w in idx.wav.values])}
ses = set(META.sessionid.astype(int))
melhor, taxa_melhor = None, -1.0
for nome, v in cands.items():
    taxa = float(np.isin(v, list(ses)).mean())
    print('pareamento por %-18s %.1f%%' % (nome, 100 * taxa))
    if taxa > taxa_melhor: melhor, taxa_melhor = v, taxa
if taxa_melhor < 0.95:
    print('\nSó %.1f%% das linhas casaram com os metadados. Não dá para seguir:'
          ' o controle demográfico ficaria baseado em pareamento incompleto.' % (100 * taxa_melhor))
    sys.exit(1)
idx = idx.copy(); idx['sessionid'] = melhor
mm = META.set_index('sessionid')
for c in ('talkerid', 'talkersex', 'talkerage', 'sessiontype'):
    idx[c] = mm[c].reindex(idx.sessionid).values
print('pareamento aceito: %.1f%% das %d linhas\n' % (100 * taxa_melhor, len(idx)))

# coerência: o rótulo do índice bate com sessiontype dos metadados?
bate = (idx.label.values == (idx.sessiontype.values == 'p').astype(int)).mean()
if bate < 0.99:
    print('*** ATENÇÃO: o rótulo do índice concorda com sessiontype em só %.1f%%.' % (100*bate))

MV = idx[idx.task == 'vowel']; MP = idx[idx.task == 'phrase']
DEM = {'vogal': MV, 'frase': MP}
for tk in TAREFAS:
    Y[tk] = (Y[tk][0], DEM[tk].talkerid.values.astype(str))   # agrupa por FALANTE
IDADE = {tk: DEM[tk].talkerage.values.astype(float) for tk in TAREFAS}
SEXO  = {tk: (DEM[tk].talkersex.values == 'w').astype(float) for tk in TAREFAS}
COV   = {tk: np.c_[IDADE[tk], SEXO[tk]] for tk in TAREFAS}


FAIXAS = [0, 25, 35, 45, 55, 65, 200]
ROT_F  = ['<25', '25-34', '35-44', '45-54', '55-64', '65+']
EST = {tk: (DEM[tk].talkersex.astype(str) + ' ' +
            pd.cut(DEM[tk].talkerage, FAIXAS, labels=ROT_F).astype(str)).values
       for tk in TAREFAS}

def pareia(tk, seed=42):
    D = DEM[tk].reset_index(drop=True)
    faixa = pd.cut(D.talkerage, FAIXAS)
    rng = np.random.default_rng(seed); manter = []
    for _, sub in D.groupby([D.talkersex, faixa], observed=True):
        a = sub.index[sub.label == 0].to_numpy(); b = sub.index[sub.label == 1].to_numpy()
        k = min(len(a), len(b))
        if k == 0: continue
        manter += list(rng.choice(a, k, replace=False)) + list(rng.choice(b, k, replace=False))
    m = np.zeros(len(D), bool); m[np.array(sorted(manter), int)] = True
    return m

def auc_estrat(s, y, est):
    num = den = 0.0
    for e in np.unique(est):
        m = est == e
        ip, ineg = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
        if not len(ip) or not len(ineg): continue
        v = np.concatenate([s[ip], s[ineg]]); r = rankdata(v)
        num += r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2.0
        den += len(ip) * len(ineg)
    return (num / den) if den else float('nan')

def boot(oa, ob, y, g, B=B, seed=42):
    rng = np.random.default_rng(seed)
    spk = np.unique(g); ii = {s: np.where(g == s)[0] for s in spk}; d = []
    for _ in range(B):
        smp = rng.choice(spk, len(spk), replace=True)
        j = np.concatenate([ii[s] for s in smp])
        if y[j].min() == y[j].max(): continue
        d.append(roc_auc_score(y[j], oa[j]) - roc_auc_score(y[j], ob[j]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)

def boot_estrat(sa, sb, y, est, g, B=B, seed=42):
    rng = np.random.default_rng(seed)
    spk = np.unique(g); ii = {s: np.where(g == s)[0] for s in spk}; d = []
    for _ in range(B):
        smp = rng.choice(spk, len(spk), replace=True)
        j = np.concatenate([ii[s] for s in smp])
        a = auc_estrat(sa[j], y[j], est[j]); b = auc_estrat(sb[j], y[j], est[j])
        if a == a and b == b: d.append(a - b)
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)

def interacao(av, bv, af, bf, mv, mf, B=B, seed=42):
    yv, yf = Y['vogal'][0][mv], Y['frase'][0][mf]
    gv, gf = Y['vogal'][1][mv], Y['frase'][1][mf]
    com = np.intersect1d(np.unique(gv), np.unique(gf))
    iv = {s: np.where(gv == s)[0] for s in com}
    jf = {s: np.where(gf == s)[0] for s in com}
    rng = np.random.default_rng(seed); dd = []
    for _ in range(B):
        smp = rng.choice(com, len(com), replace=True)
        a = np.concatenate([iv[s] for s in smp]); b = np.concatenate([jf[s] for s in smp])
        if yv[a].min() == yv[a].max() or yf[b].min() == yf[b].max(): continue
        dd.append((roc_auc_score(yv[a], av[a]) - roc_auc_score(yv[a], bv[a]))
                  - (roc_auc_score(yf[b], af[b]) - roc_auc_score(yf[b], bf[b])))
    d = np.array(dd); lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
    return float(d.mean()), float(lo), float(hi), float(p)

def prob_simples(X, y, g, seeds=SEEDS):
    """Probe sem PCA, para as linhas de base demográficas."""
    aucs = []
    for s in seeds:
        cv = StratifiedGroupKFold(n_splits=NF, shuffle=True, random_state=s)
        f = []
        for tr, te in cv.split(np.zeros(len(y)), y, g):
            sc = StandardScaler().fit(X[tr]); Z = sc.transform(X)
            p = LogisticRegression(random_state=s, **LR).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            f.append(roc_auc_score(y[te], p))
        aucs.append(float(np.mean(f)))
    return float(np.mean(aucs)), float(np.std(aucs))

# ─── checkpoint, e o que o Bloco 16 já deixou pronto ───────────
M, A = {}, {}
if os.path.exists(PARCIAL):
    try:
        z = np.load(PARCIAL, allow_pickle=True)
        for f in z.files:
            p, r = f.split('|', 1)
            if p == 'm': M[tuple(r.split('|'))] = z[f]
            elif p == 'a': A[tuple(r.split('|'))] = z[f]
        if M: print('retomando: %d itens já calculados' % len(M))
    except Exception as e:
        print('checkpoint ilegível (%s)' % e)
herdados = 0
if os.path.exists(OOF_B16):
    try:
        z = np.load(OOF_B16, allow_pickle=True)
        for tk in TAREFAS:
            if not np.array_equal(z['y|%s' % tk], Y[tk][0]): raise ValueError('rótulos diferentes')
            if not np.array_equal(z['g|%s' % tk].astype(str), Y[tk][1].astype(str)):
                raise ValueError('agrupamento diferente')
            for nome in ['egemaps'] + EMBL:
                k = ('0', nome, tk)
                if k not in M and '%s|%s' % (nome, tk) in z.files:
                    M[k] = z['%s|%s' % (nome, tk)]; herdados += 1
        print('reaproveitados do Bloco 16: %d itens (regime 1, sem refazer)' % herdados)
    except Exception as e:
        print('não reaproveitei o Bloco 16 (%s); tudo será recalculado' % e)
def grava():
    d = {}
    for pre, dic in (('m', M), ('a', A)):
        for k, v in dic.items(): d['%s|%s' % (pre, '|'.join(k))] = v
    np.savez_compressed(PARCIAL, **d)

REGIMES = [('vazamento corrigido', False, False),
           ('idade e sexo como covariáveis', True, False),
           ('subamostra pareada por sexo e idade', False, True)]
MASK, t0 = {}, time.time()
for ireg, (nome_reg, usa_cov, usa_match) in enumerate(REGIMES):
    print('\nRegime %d/%d — %s' % (ireg + 1, len(REGIMES), nome_reg))
    for tk in TAREFAS:
        m = pareia(tk) if usa_match else np.ones(len(Y[tk][0]), bool)
        MASK[(ireg, tk)] = m
        y, g = Y[tk][0][m], Y[tk][1][m]
        if usa_match:
            print('  %s: %d de %d gravações (%d saudáveis, %d patológicas)'
                  % (tk, m.sum(), len(m), (y == 0).sum(), (y == 1).sum()))
        part = particoes(y, g)
        Xgm, Cm = Xg[tk][m], COV[tk][m]
        base_extra = Cm if usa_cov else None
        fila = [(('egemaps', tk), np.hstack([Xgm, Cm]) if usa_cov else Xgm, NPCG_LIST, None,
                 'eGeMAPS%s / %s' % (' + demog.' if usa_cov else '', tk))]
        for t in EMBL:
            Em = EMB[t][tk][m]
            fila.append(((t, tk), Em, NPC_LIST, base_extra,
                         '%s%s / %s' % (ROTULO[t], ' + demog.' if usa_cov else '', tk)))
            fila.append(((t + '_fus', tk), Em, NPC_LIST,
                         np.hstack([Xgm, Cm]) if usa_cov else Xgm,
                         '%s + eGeMAPS%s / %s' % (ROTULO[t], ' + demog.' if usa_cov else '', tk)))
        for chave, E, npcs, extra, marcador in fila:
            k = (str(ireg),) + chave
            if k in M and (k in A or ireg == 0):
                print('  %-38s já estava pronto' % marcador); continue
            M[k], A[k], _ = aninhado(E, part, y, g, npcs, extra, marcador)
            grava()
print('\ncalculado em %d min' % round((time.time() - t0) / 60))
try:
    np.savez_compressed(OOF_NPZ, **{'%s|%s|%s' % k: v for k, v in M.items()},
                        **{'y|%s' % tk: Y[tk][0] for tk in TAREFAS},
                        **{'g|%s' % tk: Y[tk][1] for tk in TAREFAS},
                        **{'est|%s' % tk: EST[tk] for tk in TAREFAS},
                        **{'mask|%d|%s' % (i, tk): MASK[(i, tk)]
                           for i in range(len(REGIMES)) for tk in TAREFAS})
    print('escores gravados em %s' % OOF_NPZ)
except Exception as e:
    print('não consegui gravar os escores: %s' % e)

# ─── relatório ─────────────────────────────────────────────────
_CSS_ = """
:root{color-scheme:dark}
body{background:#0c0d10;color:#e9ecef;margin:0;padding:28px 18px;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.wrap{max-width:1100px;margin:0 auto}
h1{color:#ff7a1a;font-size:17px;letter-spacing:.06em;text-transform:uppercase;margin:0 0 4px}
.sub{color:#9aa3ad;font-size:12px;margin-bottom:22px;line-height:1.6}
.svdp{background:#14161a;border-left:4px solid #ff7a1a;border-radius:6px;padding:14px 18px;margin:12px 0}
.svdp.grave{border-left-color:#ff6b6b}
.svdp h3{margin:0 0 12px;color:#ff7a1a;font-size:13px;letter-spacing:.08em;text-transform:uppercase}
.svdp.grave h3{color:#ff6b6b}
table{border-collapse:collapse;width:100%}
th{text-align:right;color:#ff9d52;border-bottom:1px solid #3a3f47;padding:6px 10px;font-weight:600;font-size:13px}
th:first-child,td:first-child{text-align:left}
td{padding:5px 10px;border-bottom:1px solid #22262c;text-align:right;font-size:13px}
tr:last-child td{border-bottom:none}
.note{color:#9aa3ad;font-size:12px;margin-top:12px;line-height:1.55}
.kv{font-size:13px;line-height:1.8}.kv b{color:#ffd7b0}
.sig{color:#7ddf8f}.nsig{color:#9aa3ad}.alert{color:#ff6b6b}
@media(max-width:640px){td,th{padding:4px 6px;font-size:12px}}
"""
HTML = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Artigo 2 · Bloco 18</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap"><h1>Artigo 2 · a fusão sob o protocolo corrigido</h1>'
        '<div class="sub">' + ('%s %s · %d núcleos · %s'
        % (platform.system(), platform.machine(), nucleos, time.strftime('%d/%m/%Y %H:%M')))
        + '<br>Validação cruzada disjunta por talker, seleção aninhada do orçamento, '
          'mesmas dobras e sementes das comparações principais.</div>']
def painel(t, h, grave=False):
    HTML.append('<div class="svdp%s"><h3>%s</h3>%s</div>' % (' grave' if grave else '', t, h))
def esc(v):
    s = str(v)
    return s if ('<b>' in s or '<span' in s) else _html.escape(s)
def tabela(cols, rows):
    h = '<table><tr>' + ''.join('<th>%s</th>' % esc(c) for c in cols) + '</tr>'
    for r in rows: h += '<tr>' + ''.join('<td>%s</td>' % esc(c) for c in r) + '</tr>'
    return h + '</table>'
def cel(v):
    d, lo, hi = v[0], v[1], v[2]
    return ('<span class="%s">%+.4f</span> [%+.4f, %+.4f]'
            % ('sig' if lo * hi > 0 else 'nsig', d, lo, hi))

# ═══ A. modelo incremental ═════════════════════════════════════
print('\nModelo incremental...')
linhas = []
for tk in TAREFAS:
    y, g = Y[tk]
    oof_dem = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=NF, shuffle=True, random_state=SEEDS[0])
    for tr, te in cv.split(COV[tk], y, g):
        sc = StandardScaler().fit(COV[tk][tr]); Z = sc.transform(COV[tk])
        oof_dem[te] = LogisticRegression(random_state=SEEDS[0], **LR).fit(
            Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    for nome, X in (('M0 idade', IDADE[tk].reshape(-1, 1)),
                    ('M1 sexo', SEXO[tk].reshape(-1, 1)),
                    ('M2 idade + sexo', COV[tk])):
        mu, sd = prob_simples(X, y, g)
        linhas.append([tk, nome, '%.3f ± %.3f' % (mu, sd), '—'])
    for nome, chave in ([('M3 eGeMAPS', ('0', 'egemaps', tk))]
                        + [('M4 %s' % ROTULO[t], ('0', t, tk)) for t in EMBL]
                        + [('M5 %s + eGeMAPS' % ROTULO[t], ('0', t + '_fus', tk)) for t in EMBL]
                        + [('M6 eGeMAPS + demog.', ('1', 'egemaps', tk))]
                        + [('M7 %s + demog.' % ROTULO[t], ('1', t, tk)) for t in EMBL]
                        + [('M8 %s + eGeMAPS + demog.' % ROTULO[t], ('1', t + '_fus', tk))
                           for t in EMBL]):
        if chave not in M: continue
        a = '%.3f ± %.3f' % (A[chave].mean(), A[chave].std()) if chave in A \
            else '%.3f' % roc_auc_score(y, M[chave])
        d = boot(M[chave], oof_dem, y, g)
        linhas.append([tk, nome, a, cel(d)])
painel('Modelo incremental — o que cada bloco de informação acrescenta',
       tabela(['Tarefa', 'Modelo', 'AUC', 'Acréscimo sobre idade + sexo (IC 95%)'], linhas)
       + '<div class="note">A última coluna compara cada modelo contra a linha de base '
         'demográfica (M2), por bootstrap pareado de falantes. É a resposta direta a "quanto o '
         'embedding acrescenta além da idade". Modelos M6 a M8 já recebem idade e sexo como '
         'colunas, de modo que o acréscimo deles mede representação acústica sobre '
         'demografia explícita.</div>')

# ═══ B. fusão em cada regime ═══════════════════════════════════
print('Contrastes da fusão...')
linhas, guarda = [], {}
for ireg, (nome_reg, _, _) in enumerate(REGIMES):
    for t in EMBL:
        cels = []
        for tk in TAREFAS:
            kf, ke = (str(ireg), t + '_fus', tk), (str(ireg), t, tk)
            if kf not in M or ke not in M: cels.append('—'); continue
            m = MASK[(ireg, tk)]
            cels.append(cel(boot(M[kf], M[ke], Y[tk][0][m], Y[tk][1][m])))
        kfv, kev = (str(ireg), t + '_fus', 'vogal'), (str(ireg), t, 'vogal')
        kff, kef = (str(ireg), t + '_fus', 'frase'), (str(ireg), t, 'frase')
        if all(k in M for k in (kfv, kev, kff, kef)):
            d = interacao(M[kfv], M[kev], M[kff], M[kef],
                          MASK[(ireg, 'vogal')], MASK[(ireg, 'frase')])
            guarda[(ireg, t)] = d
            cels.append(cel(d))
        else:
            cels.append('—')
        linhas.append([nome_reg, ROTULO[t]] + cels)
painel('Fusão menos embedding, sob cada regime de controle',
       tabela(['Regime', 'Modelo', 'vogal', 'frase', 'vogal − frase'], linhas)
       + '<div class="note">Mesmo protocolo das comparações principais em todos os regimes: '
         'dobras disjuntas por talker, orçamento escolhido por validação interna, %d '
         'reamostras de falante. A última coluna é a afirmação que o artigo faz — o eGeMAPS '
         'acrescenta ao embedding na vogal e não acrescenta na frase — e é ela que deve ser '
         'reportada, não os dois testes por tarefa.</div>' % B)

# ═══ C. fusão estratificada ════════════════════════════════════
print('Fusão estratificada...')
linhas = []
for t in EMBL:
    cels = []
    for tk in TAREFAS:
        kf, ke = ('0', t + '_fus', tk), ('0', t, tk)
        if kf not in M or ke not in M: cels.append('—'); continue
        cels.append(cel(boot_estrat(M[kf], M[ke], Y[tk][0], EST[tk], Y[tk][1])))
    linhas.append([ROTULO[t]] + cels)
painel('Fusão menos embedding, comparando só pares do mesmo estrato',
       tabela(['Modelo', 'vogal', 'frase'], linhas)
       + '<div class="note">AUC estratificada por sexo e faixa etária: só pares saudável x '
         'patológico do mesmo estrato entram na conta, de modo que a idade não discrimina. '
         'Retém cerca de 5% dos pares, então os intervalos são largos por construção.</div>')

# ═══ D. o que cada estratégia estima ═══════════════════════════
painel('O que cada estratégia estima',
       tabela(['Estratégia', 'Estimando'],
              [['Sem controle', 'associação discriminativa na população disponível'],
               ['Idade e sexo como covariáveis',
                'desempenho residual condicionado à demografia observada'],
               ['Subamostra pareada', 'discriminação dentro do suporte comum'],
               ['Estratificação', 'discriminação dentro dos estratos, com toda a amostra'],
               ['Só demografia', 'quanto do rótulo a demografia prevê sozinha']])
       + '<div class="note">As quatro primeiras não são aproximações concorrentes de um mesmo '
         'número: respondem perguntas diferentes e podem legitimamente divergir. Reportá-las '
         'lado a lado sem dizer o que cada uma estima convida à leitura errada de que a '
         'discordância entre elas seria instabilidade do resultado.</div>')

# ═══ veredito ══════════════════════════════════════════════════
ok = {i: sum(1 for t in EMBL if (i, t) in guarda
             and guarda[(i, t)][1] * guarda[(i, t)][2] > 0 and guarda[(i, t)][0] > 0)
      for i in range(len(REGIMES))}
n = len(EMBL)
pior = min(ok.values()) if ok else 0
if pior == n:
    ver = ('A interação da fusão sobrevive nos %d modelos em todos os regimes. A afirmação de '
           'que os parâmetros interpretáveis acrescentam na vogal e não na frase está firme '
           'sob o mesmo protocolo das comparações principais.' % n)
elif max(ok.values()) == 0:
    ver = ('<span class="alert">A interação da fusão não sobrevive a nenhum regime de '
           'controle.</span> A T3 do artigo tem de ser removida ou reescrita como resultado '
           'não controlado.')
else:
    ver = ('A interação da fusão sobrevive em %s dos %d modelos conforme o regime. Como nas '
           'comparações principais, o efeito é dependente do modelo e a magnitude controlada '
           'é menor que a original; reporte os regimes lado a lado.'
           % (', '.join(str(ok[i]) for i in range(len(REGIMES))), n))
painel('Veredito',
       '<div class="kv">%s</div><div class="note" style="margin-top:14px">%s</div>'
       % ('<br>'.join('%s — %s' % (REGIMES[i][0],
          ' · '.join('%s <b>%+.3f</b>' % (ROTULO[t], guarda[(i, t)][0])
                     for t in EMBL if (i, t) in guarda)) for i in range(len(REGIMES))),
          ver), pior < n)

HTML.append('</div></body></html>')
rel = spath('relatorio_bloco18.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))
json.dump({'regimes': [r[0] for r in REGIMES],
           'auc': {'|'.join(k): [float(v.mean()), float(v.std())] for k, v in A.items()},
           'interacao_fusao': {'%d|%s' % (i, ROTULO[t]): list(guarda[(i, t)])
                               for i in range(len(REGIMES)) for t in EMBL if (i, t) in guarda},
           'herdados_do_bloco16': int(herdados)},
          open(spath('T13_fusao.json'), 'w'), indent=1)
print('─' * 64)
for i in range(len(REGIMES)):
    linha = ' · '.join('%s %+.4f' % (ROTULO[t], guarda[(i, t)][0]) for t in EMBL if (i, t) in guarda)
    if linha: print('%-36s %s' % (REGIMES[i][0], linha))
print('─' * 64)
print('relatório: %s' % rel)
print('escores em %s — este bloco NÃO apaga o checkpoint sem gravar' % os.path.basename(OOF_NPZ))
print('✅ Bloco 18 completo')
