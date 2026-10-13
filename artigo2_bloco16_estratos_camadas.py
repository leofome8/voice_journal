# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 16
# Contrastes dentro de estratos de idade, e a camada oculta
#
# O Bloco 15 deixou dois regimes de controle discordando de grau.
# Com idade e sexo como covariáveis a interação caiu para +0,013 /
# +0,034 / +0,029; na subamostra pareada foi +0,016 / +0,085 /
# +0,077, com intervalos largos porque a subamostra é pequena. Os
# dois respondem perguntas diferentes e nenhum resolve o impasse.
#
#   A. ESTRATOS. A AUC estratificada só compara pares saudável x
#      patológico que caem no MESMO estrato de sexo e faixa etária.
#      Dentro de um estrato a idade é quase constante, então ela
#      não pode discriminar — e nenhuma gravação é descartada, ao
#      contrário do pareamento. É a mesma ideia do pareamento com
#      toda a amostra, e é o que um parecerista de estatística vai
#      pedir depois de ler a tabela do Bloco 15.
#
#   B. CAMADA. A camada 4 foi fixada sem validação aninhada, ao
#      contrário do orçamento de componentes — é a objeção que o
#      próprio trabalho ensina a fazer. Aninhar exigiria extrair a
#      bateria de vogais em várias camadas, o que é GPU sobre o
#      áudio. O que dá para fazer com o que está extraído é a
#      sensibilidade no braço da FRASE, onde há mais de uma camada
#      no cache. O bloco descobre sozinho quais existem, mede o
#      contraste em cada uma, e declara explicitamente que a vogal
#      só foi extraída na camada 4.
#
# Tudo agrupado por talkerid, como no Bloco 15. Os escores ficam
# gravados no fim, para que nenhum bloco futuro precise refazer.
#
# CUSTO: ~15 min em 20 núcleos, com checkpoint por item.
# ═══════════════════════════════════════════════════════════════
import os, sys, json, glob, time, platform, numpy as np, pandas as pd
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
PARCIAL = spath('a2_parcial_estratos.npz')
OOF_NPZ = spath('a2_oof_estratos.npz')

nucleos = os.cpu_count() or 1
# Com a saída redirecionada para arquivo, o progresso por dobra viraria
# centenas de linhas; nesse caso só a linha de conclusão é impressa.
TTY = sys.stdout.isatty()
print('─' * 64)
print('Artigo 2 · Bloco 16 · estratos de idade e camada oculta')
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

# ─── AUC estratificada ─────────────────────────────────────────
def auc_estrat(s, y, est):
    """Só pares saudável x patológico do MESMO estrato entram na
    conta. Dentro do estrato a idade é quase constante, então ela
    não separa os grupos — e nenhuma linha é descartada."""
    num = den = 0.0
    for e in np.unique(est):
        m = est == e
        ip, ineg = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
        if not len(ip) or not len(ineg): continue
        v = np.concatenate([s[ip], s[ineg]]); r = rankdata(v)
        num += r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2.0
        den += len(ip) * len(ineg)
    return (num / den) if den else float('nan')

def pares_por_estrato(y, est):
    out = {}
    for e in np.unique(est):
        m = est == e
        out[e] = (int((m & (y == 1)).sum()), int((m & (y == 0)).sum()))
    return out

def boot_estrat(sa, sb, y, est, g, B=B, seed=42):
    rng = np.random.default_rng(seed)
    spk = np.unique(g); ii = {s: np.where(g == s)[0] for s in spk}; d = []
    for _ in range(B):
        smp = rng.choice(spk, len(spk), replace=True)
        j = np.concatenate([ii[s] for s in smp])
        a = auc_estrat(sa[j], y[j], est[j]); b = auc_estrat(sb[j], y[j], est[j])
        if a == a and b == b: d.append(a - b)
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
    return float(d.mean()), float(lo), float(hi), float(p)

def inter_estrat(av, bv, af, bf, B=B, seed=42):
    """Interação com AUC estratificada, reamostragem pareada."""
    yv, yf = Y['vogal'][0], Y['frase'][0]
    gv, gf = Y['vogal'][1], Y['frase'][1]
    ev, ef = EST['vogal'], EST['frase']
    com = np.intersect1d(np.unique(gv), np.unique(gf))
    iv = {s: np.where(gv == s)[0] for s in com}
    jf = {s: np.where(gf == s)[0] for s in com}
    rng = np.random.default_rng(seed); dv, df, dd = [], [], []
    for _ in range(B):
        smp = rng.choice(com, len(com), replace=True)
        a = np.concatenate([iv[s] for s in smp]); b = np.concatenate([jf[s] for s in smp])
        cv = auc_estrat(av[a], yv[a], ev[a]) - auc_estrat(bv[a], yv[a], ev[a])
        cf = auc_estrat(af[b], yf[b], ef[b]) - auc_estrat(bf[b], yf[b], ef[b])
        if cv != cv or cf != cf: continue
        dv.append(cv); df.append(cf); dd.append(cf - cv)
    out = []
    for d in (np.array(dv), np.array(df), np.array(dd)):
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
        out.append((float(d.mean()), float(lo), float(hi), float(p)))
    return out

def boot(oa, ob, y, g, B=B, seed=42):
    rng = np.random.default_rng(seed)
    spk = np.unique(g); ii = {s: np.where(g == s)[0] for s in spk}; d = []
    for _ in range(B):
        smp = rng.choice(spk, len(spk), replace=True)
        j = np.concatenate([ii[s] for s in smp])
        if y[j].min() == y[j].max(): continue
        d.append(roc_auc_score(y[j], oa[j]) - roc_auc_score(y[j], ob[j]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
    return float(d.mean()), float(lo), float(hi), float(p)

# ─── camadas disponíveis no cache ──────────────────────────────
import re as _re
CAMADAS = {}
for t in MODELOS:
    achadas = {}
    for f in glob.glob(dpath('emb_%s_layers_*_L*.npy' % t)):
        m = _re.search(r'_L(\d+)\.npy$', os.path.basename(f))
        if m: achadas[int(m.group(1))] = f
    if achadas: CAMADAS[t] = achadas
print('camadas no cache (braço da frase):')
for t, a in CAMADAS.items():
    print('  %-12s %s' % (ROTULO[t], ', '.join('L%d' % k for k in sorted(a))))
print('braço da vogal: só vowagg_L4 — a sensibilidade por camada não é '
      'mensurável ali sem nova extração.\n')

# ─── checkpoint ────────────────────────────────────────────────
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
def grava():
    d = {}
    for pre, dic in (('m', M), ('a', A)):
        for k, v in dic.items(): d['%s|%s' % (pre, '|'.join(k))] = v
    np.savez_compressed(PARCIAL, **d)

t0 = time.time()
PART = {tk: particoes(*Y[tk]) for tk in TAREFAS}
print('Parte A — seleção aninhada, agrupada por talkerid')
for tk in TAREFAS:
    y, g = Y[tk]
    fila = [(('egemaps', tk), Xg[tk], NPCG_LIST, None, 'eGeMAPS / %s' % tk)]
    for t in EMBL:
        fila.append(((t, tk), EMB[t][tk], NPC_LIST, None, '%s / %s' % (ROTULO[t], tk)))
    for chave, E, npcs, extra, marcador in fila:
        if chave in M:
            print('  %-30s já estava pronto' % marcador); continue
        M[chave], A[chave], _ = aninhado(E, PART[tk], y, g, npcs, extra, marcador)
        grava()

print('\nParte B — camadas alternativas, só no braço da frase')
for t in CAMADAS:
    if t not in EMB: continue
    for cam in sorted(CAMADAS[t]):
        chave = ('%s_L%d' % (t, cam), 'frase')
        if chave in M:
            print('  %-30s já estava pronto' % ('%s L%d / frase' % (ROTULO[t], cam))); continue
        E = np.load(CAMADAS[t][cam])
        if E.shape[0] == len(idx): E = E[(idx.task == 'phrase').values]
        if E.shape[0] != len(Y['frase'][0]):
            print('  %s L%d: formato inesperado (%d linhas), pulando' % (ROTULO[t], cam, E.shape[0]))
            continue
        M[chave], A[chave], _ = aninhado(E, PART['frase'], *Y['frase'], NPC_LIST, None,
                                         '%s L%d / frase' % (ROTULO[t], cam))
        grava()
print('\ncalculado em %d min' % round((time.time() - t0) / 60))
try:
    np.savez_compressed(OOF_NPZ, **{'%s|%s' % k: v for k, v in M.items()},
                        **{'y|%s' % tk: Y[tk][0] for tk in TAREFAS},
                        **{'g|%s' % tk: Y[tk][1] for tk in TAREFAS},
                        **{'est|%s' % tk: EST[tk] for tk in TAREFAS})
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
.svdp{background:#14161a;border-left:4px solid #ff7a1a;border-radius:6px;
padding:14px 18px;margin:12px 0}
.svdp.grave{border-left-color:#ff6b6b}
.svdp h3{margin:0 0 12px;color:#ff7a1a;font-size:13px;letter-spacing:.08em;
text-transform:uppercase}
.svdp.grave h3{color:#ff6b6b}
table{border-collapse:collapse;width:100%}
th{text-align:right;color:#ff9d52;border-bottom:1px solid #3a3f47;padding:6px 10px;
font-weight:600;font-size:13px}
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
        '<title>Artigo 2 · Bloco 16</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap">'
        '<h1>Artigo 2 · contrastes dentro de estratos de idade, e a camada oculta</h1>'
        '<div class="sub">' +
        ('%s %s · %d núcleos · %s' % (platform.system(), platform.machine(), nucleos,
                                      time.strftime('%d/%m/%Y %H:%M'))) + '</div>']
def painel(t, h, grave=False):
    HTML.append('<div class="svdp%s"><h3>%s</h3>%s</div>' % (' grave' if grave else '', t, h))
def tabela(cols, rows):
    h = '<table><tr>' + ''.join('<th>%s</th>' % c for c in cols) + '</tr>'
    for r in rows: h += '<tr>' + ''.join('<td>%s</td>' % c for c in r) + '</tr>'
    return h + '</table>'
def cel(v):
    d, lo, hi, p = v
    return ('<span class="%s">%+.4f</span> [%+.4f, %+.4f]'
            % ('sig' if lo * hi > 0 else 'nsig', d, lo, hi))

# ═══ 1. quanto da amostra sobrevive à estratificação ═══════════
linhas, tot_par, tot_bruto = [], 0, 0
for tk in TAREFAS:
    y, est = Y[tk][0], EST[tk]
    pares = pares_por_estrato(y, est)
    bruto = int((y == 1).sum()) * int((y == 0).sum())
    dentro = sum(p * n for p, n in pares.values())
    tot_par += dentro; tot_bruto += bruto
    for e in sorted(pares):
        p, n = pares[e]
        linhas.append([tk, e, '%d' % n, '%d' % p, '%d' % (p * n),
                       '%.1f%%' % (100 * p * n / dentro) if dentro else '—'])
    linhas.append(['<b>%s</b>' % tk, '<b>total</b>', '<b>%d</b>' % (y == 0).sum(),
                   '<b>%d</b>' % (y == 1).sum(), '<b>%d</b>' % dentro,
                   '<b>%.0f%% do bruto</b>' % (100 * dentro / bruto)])
painel('Quanto da amostra sobrevive à estratificação',
       tabela(['Tarefa', 'Estrato', 'saudáveis', 'patológicos', 'pares comparáveis',
               'peso'], linhas)
       + '<div class="note">A AUC estratificada só compara pares que caem no mesmo estrato de '
         'sexo e faixa etária. Nenhuma gravação é descartada, mas os pares entre estratos — '
         'que são justamente os que a idade resolveria sozinha — deixam de contar. Restam '
         '%.0f%% dos pares. Um estrato com peso muito alto domina o resultado; se isso '
         'acontecer, vale reportar também a faixa etária isolada.</div>'
       % (100 * tot_par / tot_bruto))

# ═══ 2. desempenho bruto e estratificado ═══════════════════════
linhas, S = [], {}
for tk in TAREFAS:
    y, est, g = Y[tk][0], EST[tk], Y[tk][1]
    for t in ['egemaps'] + EMBL:
        bruta = roc_auc_score(y, M[(t, tk)])
        estr = auc_estrat(M[(t, tk)], y, est)
        S[(t, tk)] = estr
        linhas.append([tk, ROTULO.get(t, 'eGeMAPS'), '%.3f' % bruta, '%.3f' % estr,
                       '<span class="alert">%+.3f</span>' % (estr - bruta)])
# idade sozinha, para referência
for tk in TAREFAS:
    y, est, g = Y[tk][0], EST[tk], Y[tk][1]
    cv = StratifiedGroupKFold(n_splits=NF, shuffle=True, random_state=SEEDS[0])
    oof = np.zeros(len(y)); X = IDADE[tk].reshape(-1, 1)
    for tr, te in cv.split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        oof[te] = LogisticRegression(random_state=SEEDS[0], **LR).fit(
            sc.transform(X)[tr], y[tr]).predict_proba(sc.transform(X)[te])[:, 1]
    linhas.append([tk, '<b>só idade</b>', '<b>%.3f</b>' % roc_auc_score(y, oof),
                   '<b>%.3f</b>' % auc_estrat(oof, y, est),
                   '<b>%+.3f</b>' % (auc_estrat(oof, y, est) - roc_auc_score(y, oof))])
painel('Desempenho antes e depois de estratificar',
       tabela(['Tarefa', 'Representação', 'AUC bruta', 'AUC estratificada', 'diferença'], linhas)
       + '<div class="note">A linha <b>só idade</b> é o controle do próprio método: dentro dos '
         'estratos a idade quase não varia, então a AUC estratificada dela tem de cair para '
         'perto de 0,5. Se não cair, os estratos estão largos demais e a estratificação não '
         'está removendo o confundidor.</div>')

# ═══ 3. contrastes e interação, estratificados ═════════════════
linhas, guarda = [], {}
for t in EMBL:
    v = boot_estrat(M[(t, 'vogal')], M[('egemaps', 'vogal')],
                    Y['vogal'][0], EST['vogal'], Y['vogal'][1])
    f = boot_estrat(M[(t, 'frase')], M[('egemaps', 'frase')],
                    Y['frase'][0], EST['frase'], Y['frase'][1])
    _, _, d = inter_estrat(M[(t, 'vogal')], M[('egemaps', 'vogal')],
                           M[(t, 'frase')], M[('egemaps', 'frase')])
    guarda[t] = (v, f, d)
    linhas.append([ROTULO[t], cel(v), cel(f), cel(d), '%.4f' % d[3]])
REF = {'hubert': (+0.0501, +0.0126, +0.0156), 'wav2vec2pt': (+0.0614, +0.0337, +0.0845),
       'wavlm': (+0.0645, +0.0286, +0.0767)}
painel('Contrastes dentro dos estratos',
       tabela(['Modelo', 'vogal: emb − eGeMAPS', 'frase: emb − eGeMAPS', 'frase − vogal', 'p'],
              linhas)
       + '<div class="note">Tudo calculado com AUC estratificada e reamostragem por falante. '
         'Para comparar: sem controle a interação era %s; com idade e sexo como covariáveis, '
         '%s; na subamostra pareada, %s. Esta tabela usa as %d gravações inteiras e não '
         'condiciona o classificador à idade — é o meio-termo entre os dois regimes do Bloco '
         '15.</div>'
       % (' / '.join('%+.3f' % REF[t][0] for t in EMBL),
          ' / '.join('%+.3f' % REF[t][1] for t in EMBL),
          ' / '.join('%+.3f' % REF[t][2] for t in EMBL), len(Y['vogal'][0])))

# ═══ 4. camada oculta ══════════════════════════════════════════
linhas = []
for t in EMBL:
    cams = sorted(c for c in CAMADAS.get(t, {}) if ('%s_L%d' % (t, c), 'frase') in M)
    if not cams: continue
    for cam in cams:
        k = ('%s_L%d' % (t, cam), 'frase')
        d, lo, hi, p = boot(M[k], M[('egemaps', 'frase')], *Y['frase'])
        de, loe, hie, _ = boot_estrat(M[k], M[('egemaps', 'frase')],
                                      Y['frase'][0], EST['frase'], Y['frase'][1])
        linhas.append(['%s' % ROTULO[t], 'L%d' % cam,
                       '%.3f' % A[k].mean(),
                       '<span class="%s">%+.4f</span> [%+.4f, %+.4f]'
                       % ('sig' if lo * hi > 0 else 'nsig', d, lo, hi),
                       '<span class="%s">%+.4f</span>' % ('sig' if loe * hie > 0 else 'nsig', de)])
painel('Sensibilidade à camada — braço da frase',
       tabela(['Modelo', 'Camada', 'AUC', 'contraste bruto contra eGeMAPS',
               'estratificado'], linhas)
       + '<div class="note">A camada 4 foi fixada sem validação aninhada, ao contrário do '
         'orçamento de componentes. Esta tabela mede o tamanho do efeito onde ele é '
         'mensurável. <b>O braço da vogal foi extraído apenas na camada 4</b>, então a mesma '
         'verificação não é possível ali sem nova extração com GPU — e isso tem de ser dito no '
         'artigo. Como o eGeMAPS não tem camada, escolher a camada pelo desempenho favorece o '
         'embedding nos dois braços; na interação, que é uma diferença, boa parte desse favor '
         'se cancela.</div>')

# ═══ veredito ══════════════════════════════════════════════════
ok = sum(1 for t in EMBL if guarda[t][2][1] * guarda[t][2][2] > 0 and guarda[t][2][0] > 0)
med = float(np.mean([guarda[t][2][0] for t in EMBL]))
n = len(EMBL)
if ok == n:
    ver = ('A interação sobrevive nos %d modelos quando só pares da mesma faixa etária e do '
           'mesmo sexo são comparados, usando a amostra inteira. Somada aos outros dois '
           'regimes, a conclusão é que o efeito de tarefa é real e menor do que parecia: a '
           'idade explicava parte dele, não tudo.' % n)
elif ok:
    ver = ('A interação sobrevive em %d dos %d modelos sob estratificação. O artigo deve '
           'afirmar o efeito de tarefa por modelo, com a magnitude controlada, e reportar os '
           'três regimes lado a lado.' % (ok, n))
else:
    ver = ('<span class="alert">A interação não sobrevive à estratificação em nenhum '
           'modelo.</span> Comparando só falantes da mesma faixa etária e sexo, a vantagem '
           'maior na frase desaparece. O achado do artigo passa a ser o confundidor, e a '
           'assimetria entre tarefas deve ser reportada como explicada por ele.')
painel('Veredito',
       '<div class="kv">interação estratificada — %s</div>'
       '<div class="kv">média <b>%+.4f</b> &nbsp;·&nbsp; sem controle <b>%+.4f</b></div>'
       '<div class="note" style="margin-top:14px">%s</div>'
       % (' · '.join('%s <b>%+.3f</b>' % (ROTULO[t], guarda[t][2][0]) for t in EMBL),
          med, float(np.mean([REF[t][0] for t in EMBL])), ver), ok < n)

HTML.append('</div></body></html>')
rel = spath('relatorio_bloco16.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))
json.dump({'pares_retidos': float(tot_par / tot_bruto),
           'auc_estratificada': {'%s|%s' % k: float(v) for k, v in S.items()},
           'contrastes_estratificados': {ROTULO[t]: {'vogal': guarda[t][0],
                                                     'frase': guarda[t][1],
                                                     'frase_menos_vogal': guarda[t][2]}
                                         for t in EMBL},
           'camadas': {t: sorted(CAMADAS.get(t, {})) for t in EMBL}},
          open(spath('T11_estratos.json'), 'w'), indent=1)
try: os.remove(PARCIAL)
except OSError: pass
print('─' * 64)
for t in EMBL:
    d = guarda[t][2]
    print('interação estratificada %-12s %+.4f  [%+.4f, %+.4f]  p=%.4f'
          % (ROTULO[t], d[0], d[1], d[2], d[3]))
print('pares retidos pela estratificação: %.0f%%' % (100 * tot_par / tot_bruto))
print('─' * 64)
print('relatório: %s' % rel)
print('✅ Bloco 16 completo')
