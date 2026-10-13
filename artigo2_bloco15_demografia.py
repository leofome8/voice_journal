# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 15
# O confundidor demográfico e o vazamento de falante
#
# Os metadados da SVD (svd_information.csv, raspados do site pelo
# grupo do arXiv:2410.10537) mudam duas coisas de uma vez.
#
# 1. IDADE. Na SVD inteira, os patológicos são em média 23 anos
#    mais velhos que os saudáveis, nos dois sexos. Um classificador
#    que recebe SOMENTE a idade atinge AUC 0,871 — acima do eGeMAPS
#    na vogal (0,836) e perto dos embeddings na frase (0,906-0,912).
#    Se a fala encadeada revela idade melhor que a vogal sustentada,
#    e se o embedding lê idade melhor que 88 descritores fixos,
#    então a interação que o Bloco 14 mediu pode ser, em parte, uma
#    interação entre representação e leitura de traço de falante.
#
# 2. FALANTE. A tabela tem sessionid E talkerid, e eles não são a
#    mesma coisa: 2225 sessões pertencem a 1853 falantes. 200
#    falantes têm mais de uma sessão, e 21 aparecem como saudáveis
#    numa e como patológicos noutra. Como o índice deste trabalho
#    derivou a identidade do falante do identificador de SESSÃO, a
#    partição "disjunta por falante" pode não ser disjunta.
#
# O bloco faz o diagnóstico e depois o controle:
#
#   A. Junta o índice aos metadados e audita o pareamento.
#   B. Composição do subcorpus: idade e sexo por grupo.
#   C. Vazamento: sessões que dividem falante; falantes em ambos
#      os rótulos.
#   D. Linha de base demográfica: AUC só com idade, só com sexo,
#      e com os dois, em cada tarefa.
#   E. MECANISMO. Quanto de idade e de sexo cada representação
#      carrega, em cada tarefa, fora da dobra. É o teste que
#      decide se a explicação alternativa é viva.
#   F. CONTROLE, em três regimes, todos agrupados por TALKERID:
#      1. só o vazamento corrigido;
#      2. eGeMAPS + idade + sexo como linha de base, contra
#         embedding + idade + sexo — a comparação dura;
#      3. subamostra pareada por sexo x faixa etária.
#      Cada regime devolve os contrastes e a interação.
#
# Precisa de svd_information.csv na mesma pasta dos dados.
#
# CUSTO: os três regimes refazem a seleção aninhada. Numa máquina
# de 20 núcleos, algo entre 35 e 45 min. Há checkpoint: se cair ou
# se você interromper, rodar de novo retoma de onde parou.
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
PARCIAL = spath('a2_parcial_demografia.npz')

nucleos = os.cpu_count() or 1
# Com a saída redirecionada para arquivo, o progresso por dobra viraria
# centenas de linhas; nesse caso só a linha de conclusão é impressa.
TTY = sys.stdout.isatty()
print('─' * 64)
print('Artigo 2 · Bloco 15 · demografia, vazamento e controle')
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
        '<title>Artigo 2 · Bloco 15</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap">'
        '<h1>Artigo 2 · o confundidor demográfico e o vazamento de falante</h1>'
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

# ═══ B. composição ═════════════════════════════════════════════
linhas, gaps = [], {}
for tk in TAREFAS:
    D = DEM[tk]
    for sx, rot in (('w', 'feminino'), ('m', 'masculino')):
        s = D[D.talkersex == sx]
        sa, pa = s[s.label == 0], s[s.label == 1]
        g = pa.talkerage.mean() - sa.talkerage.mean()
        gaps[(tk, sx)] = g
        linhas.append([tk, rot, '%d' % len(sa), '%.1f' % sa.talkerage.mean(),
                       '%d' % len(pa), '%.1f' % pa.talkerage.mean(),
                       '<span class="alert">%+.1f anos</span>' % g])
painel('Composição do subcorpus pareado',
       tabela(['Tarefa', 'Sexo', 'n saudável', 'idade média', 'n patológico', 'idade média',
               'diferença'], linhas)
       + '<div class="note">A diferença de idade entre os grupos é a coluna que importa. '
         'Ela não é um detalhe de descrição do corpus: é a variável que pode explicar boa '
         'parte do desempenho de qualquer representação que codifique idade.</div>')

# ═══ C. vazamento ══════════════════════════════════════════════
linhas, vaz_total = [], 0
for tk in TAREFAS:
    D = DEM[tk]
    por = D.groupby('talkerid').size()
    multi = int((por > 1).sum())
    sess_multi = int(por[por > 1].sum())
    tipos = D.groupby('talkerid').label.agg(lambda s: set(s))
    ambos = int(tipos.apply(lambda s: len(s) > 1).sum())
    vaz_total += sess_multi
    linhas.append([tk, '%d' % len(D), '%d' % D.talkerid.nunique(), '%d' % multi,
                   '%d (%.1f%%)' % (sess_multi, 100 * sess_multi / len(D)),
                   '<span class="%s">%d</span>' % ('alert' if ambos else 'nsig', ambos)])
grave = vaz_total > 0
painel('Vazamento — a identidade veio do identificador de sessão',
       tabela(['Tarefa', 'gravações', 'falantes reais', 'falantes com >1 sessão',
               'gravações afetadas', 'falantes nos dois rótulos'], linhas)
       + '<div class="note">Se um falante tem duas sessões e elas caem em dobras diferentes, '
         'a partição deixa de ser disjunta por falante e o modelo pode reconhecer a pessoa em '
         'vez da patologia. Pior quando o mesmo falante aparece com os dois rótulos: aí o '
         'treino ensina o rosto e o teste pergunta o diagnóstico. Deste ponto em diante todas '
         'as partições deste bloco usam <b>talkerid</b>.</div>', grave)

# ═══ D. linha de base só com demografia ════════════════════════
def prob_simples(X, y, g, seeds=SEEDS):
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

linhas, base_dem = [], {}
for tk in TAREFAS:
    y, g = Y[tk][0], Y[tk][1]
    cel_ = []
    for nome, X in (('idade', IDADE[tk].reshape(-1, 1)),
                    ('sexo', SEXO[tk].reshape(-1, 1)),
                    ('idade + sexo', COV[tk])):
        m, s = prob_simples(X, y, g)
        if nome == 'idade + sexo': base_dem[tk] = m
        cel_.append('%.3f ± %.3f' % (m, s))
    linhas.append([tk] + cel_)
painel('Linha de base demográfica — AUC sem áudio nenhum',
       tabela(['Tarefa', 'só idade', 'só sexo', 'idade + sexo'], linhas)
       + '<div class="note">Estes números não usam nenhum sinal acústico. São o piso contra o '
         'qual qualquer representação deveria ser julgada, e a literatura da SVD quase nunca '
         'os reporta. Se a idade sozinha chega perto do que as representações obtêm, o que se '
         'está medindo não é, em boa parte, detecção de patologia.</div>',
       max(base_dem.values()) > 0.80)

# ═══ E. mecanismo — quanto de idade e sexo cada representação carrega ═══
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

def decodifica(E, y_reg, y_bin, g, npc=100):
    """Fora da dobra: R² da idade e AUC do sexo a partir da
    representação. Orçamento fixo aqui de propósito — a pergunta é
    quanto de traço a representação carrega, não qual o melhor
    desempenho possível."""
    cv = StratifiedGroupKFold(n_splits=NF, shuffle=True, random_state=SEEDS[0])
    oof_a, oof_s = np.zeros(len(y_bin)), np.zeros(len(y_bin))
    for tr, te in cv.split(np.zeros(len(y_bin)), y_bin, g):
        Z = projeta(E, tr, npc)
        oof_a[te] = Ridge(alpha=1.0).fit(Z[tr], y_reg[tr]).predict(Z[te])
        oof_s[te] = LogisticRegression(random_state=SEEDS[0], **LR
                                       ).fit(Z[tr], y_bin[tr]).predict_proba(Z[te])[:, 1]
    return r2_score(y_reg, oof_a), roc_auc_score(y_bin, oof_s)

print('\nDecodificação de idade e sexo a partir de cada representação...')
linhas, dec = [], {}
for tk in TAREFAS:
    g = Y[tk][1]; sx = SEXO[tk].astype(int); ida = IDADE[tk]
    if len(np.unique(sx)) < 2: continue
    r2, auc = decodifica(Xg[tk], ida, sx, g)
    dec[('egemaps', tk)] = (r2, auc)
    linhas.append([tk, 'eGeMAPS', '%.3f' % r2, '%.3f' % auc])
    for t in EMBL:
        r2, auc = decodifica(EMB[t][tk], ida, sx, g)
        dec[(t, tk)] = (r2, auc)
        linhas.append([tk, ROTULO[t], '%.3f' % r2, '%.3f' % auc])
    print('  %s pronto' % tk)
dif = {}
for t in EMBL + ['egemaps']:
    if (t, 'vogal') in dec and (t, 'frase') in dec:
        dif[t] = dec[(t, 'frase')][0] - dec[(t, 'vogal')][0]
painel('Mecanismo — quanto de traço de falante cada representação carrega',
       tabela(['Tarefa', 'Representação', 'R² da idade', 'AUC do sexo'], linhas)
       + '<div class="note">Se a frase codificar idade muito melhor que a vogal, e se os '
         'embeddings a codificarem melhor que o eGeMAPS, a explicação alternativa está viva: '
         'a vantagem maior na frase seria vantagem em ler o falante, não em ouvir a '
         'patologia. Diferença frase menos vogal no R² da idade: %s.</div>'
       % ' · '.join('%s %+.3f' % (ROTULO.get(t, 'eGeMAPS'), v) for t, v in dif.items()))

# ═══ F. controle em três regimes ═══════════════════════════════
def interacao(a_v, b_v, a_f, b_f, mask_v, mask_f, B=B, seed=42):
    """Reamostragem única de falantes servindo às duas tarefas."""
    yv, yf = Y['vogal'][0][mask_v], Y['frase'][0][mask_f]
    gv, gf = Y['vogal'][1][mask_v], Y['frase'][1][mask_f]
    com = np.intersect1d(np.unique(gv), np.unique(gf))
    iv = {s: np.where(gv == s)[0] for s in com}
    jf = {s: np.where(gf == s)[0] for s in com}
    rng = np.random.default_rng(seed); dv, df, dd = [], [], []
    for _ in range(B):
        smp = rng.choice(com, len(com), replace=True)
        a = np.concatenate([iv[s] for s in smp]); b = np.concatenate([jf[s] for s in smp])
        if yv[a].min() == yv[a].max() or yf[b].min() == yf[b].max(): continue
        dv.append(roc_auc_score(yv[a], a_v[a]) - roc_auc_score(yv[a], b_v[a]))
        df.append(roc_auc_score(yf[b], a_f[b]) - roc_auc_score(yf[b], b_f[b]))
        dd.append(df[-1] - dv[-1])
    out = []
    for d in (np.array(dv), np.array(df), np.array(dd)):
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
        out.append((float(d.mean()), float(lo), float(hi), float(p)))
    return out

def pareia(tk, seed=42):
    """Pareamento exato grosseiro por sexo x faixa etária: de cada
    célula, o mesmo número de saudáveis e de patológicos."""
    D = DEM[tk].reset_index(drop=True)
    faixa = pd.cut(D.talkerage, [0, 25, 35, 45, 55, 65, 200])
    rng = np.random.default_rng(seed); manter = []
    for _, sub in D.groupby([D.talkersex, faixa], observed=True):
        a = sub.index[sub.label == 0].to_numpy(); b = sub.index[sub.label == 1].to_numpy()
        k = min(len(a), len(b))
        if k == 0: continue
        manter += list(rng.choice(a, k, replace=False)) + list(rng.choice(b, k, replace=False))
    m = np.zeros(len(D), bool); m[np.array(sorted(manter), int)] = True
    return m

REGIMES = [('vazamento corrigido', None, None),
           ('idade e sexo como covariáveis', 'cov', None),
           ('subamostra pareada por sexo e idade', None, 'match')]

M15, A15 = {}, {}
if os.path.exists(PARCIAL):
    try:
        z = np.load(PARCIAL, allow_pickle=True)
        for f in z.files:
            p, r = f.split('|', 1)
            if p == 'm': M15[tuple(r.split('|'))] = z[f]
            elif p == 'a': A15[tuple(r.split('|'))] = z[f]
        if M15: print('\nretomando: %d itens já calculados' % len(M15))
    except Exception as e:
        print('checkpoint ilegível (%s)' % e)
def grava15():
    d = {}
    for pre, dic in (('m', M15), ('a', A15)):
        for k, v in dic.items(): d['%s|%s' % (pre, '|'.join(k))] = v
    np.savez_compressed(PARCIAL, **d)

MASK = {}
res_reg, t0 = {}, time.time()
for ireg, (nome_reg, usa_cov, usa_match) in enumerate(REGIMES):
    print('\nRegime %d/%d — %s' % (ireg + 1, len(REGIMES), nome_reg))
    for tk in TAREFAS:
        m = pareia(tk) if usa_match else np.ones(len(Y[tk][0]), bool)
        MASK[(ireg, tk)] = m
        y, g = Y[tk][0][m], Y[tk][1][m]
        if usa_match:
            print('  %s: %d de %d gravações mantidas (%d saudáveis, %d patológicas)'
                  % (tk, m.sum(), len(m), (y == 0).sum(), (y == 1).sum()))
        part = particoes(y, g)
        extra_base = COV[tk][m] if usa_cov else None
        Xgm = Xg[tk][m]
        fila = [(('egemaps', tk), np.hstack([Xgm, COV[tk][m]]) if usa_cov else Xgm,
                 NPCG_LIST, None, 'eGeMAPS%s / %s' % (' + demog.' if usa_cov else '', tk))]
        for t in EMBL:
            Em = EMB[t][tk][m]
            fila.append(((t, tk), Em, NPC_LIST, extra_base,
                         '%s%s / %s' % (ROTULO[t], ' + demog.' if usa_cov else '', tk)))
            fila.append(((t + '_fus', tk), Em, NPC_LIST,
                         np.hstack([Xgm, COV[tk][m]]) if usa_cov else Xgm,
                         '%s + eGeMAPS / %s' % (ROTULO[t], tk)))
        for chave, E, npcs, extra, marcador in fila:
            k = (str(ireg),) + chave
            if k in M15:
                print('  %-34s já estava pronto' % marcador); continue
            M15[k], A15[k], _ = aninhado(E, part, y, g, npcs, extra, marcador)
            grava15()
print('\ncontroles calculados em %d min' % round((time.time() - t0) / 60))

# ═══ G. as tabelas dos três regimes ════════════════════════════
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

REF14 = {'HuBERT': +0.0512, 'wav2vec 2.0': +0.0608, 'WavLM': +0.0589}
linhas_auc, linhas_int, guarda = [], [], {}
for ireg, (nome_reg, _, _) in enumerate(REGIMES):
    for tk in TAREFAS:
        m = MASK[(ireg, tk)]; y = Y[tk][0][m]
        for t in ['egemaps'] + EMBL:
            k = (str(ireg), t, tk)
            if k in A15:
                linhas_auc.append([nome_reg, tk, ROTULO.get(t, 'eGeMAPS'),
                                   '%.3f ± %.3f' % (A15[k].mean(), A15[k].std())])
    for t in EMBL:
        kv, kf = (str(ireg), t, 'vogal'), (str(ireg), t, 'frase')
        ev, ef = (str(ireg), 'egemaps', 'vogal'), (str(ireg), 'egemaps', 'frase')
        if not all(x in M15 for x in (kv, kf, ev, ef)): continue
        v, f, d = interacao(M15[kv], M15[ev], M15[kf], M15[ef],
                            MASK[(ireg, 'vogal')], MASK[(ireg, 'frase')])
        guarda[(ireg, t)] = (v, f, d)
        ref = REF14[ROTULO[t]]
        linhas_int.append([nome_reg, ROTULO[t], cel(v), cel(f), cel(d),
                           '%+.4f' % ref,
                           '<span class="%s">%+.1f%%</span>'
                           % ('alert' if d[0] < 0.5 * ref else 'nsig',
                              100 * (d[0] - ref) / abs(ref))])
painel('Desempenho sob cada regime de controle',
       tabela(['Regime', 'Tarefa', 'Representação', 'AUC'], linhas_auc)
       + '<div class="note">Todas as partições agrupadas por talkerid. No regime das '
         'covariáveis, idade e sexo entram como colunas nas duas representações, de modo que '
         'a comparação continua simétrica e isola a representação.</div>')
painel('A interação sobrevive ao controle?',
       tabela(['Regime', 'Modelo', 'vogal: emb − eGeMAPS', 'frase: emb − eGeMAPS',
               'frase − vogal', 'Bloco 14', 'variação'], linhas_int)
       + '<div class="note">A coluna <b>Bloco 14</b> é a interação medida antes de qualquer '
         'controle, com a identidade derivada da sessão e sem demografia. A última coluna diz '
         'quanto dela restou. Uma queda superior à metade significa que boa parte do que o '
         'artigo chamava de efeito de tarefa era efeito de falante.</div>')

# ═══ veredito ══════════════════════════════════════════════════
def sobrev(ireg):
    return sum(1 for t in EMBL if (ireg, t) in guarda
               and guarda[(ireg, t)][2][1] * guarda[(ireg, t)][2][2] > 0
               and guarda[(ireg, t)][2][0] > 0)
n = len(EMBL)
sv = [sobrev(i) for i in range(len(REGIMES))]
medias = [np.mean([guarda[(i, t)][2][0] for t in EMBL if (i, t) in guarda])
          if any((i, t) in guarda for t in EMBL) else float('nan') for i in range(len(REGIMES))]
ref_med = np.mean(list(REF14.values()))
pior = min(sv)
if pior == n:
    ver = ('A interação sobrevive nos %d modelos em <b>todos</b> os três regimes, inclusive '
           'na subamostra pareada por idade e sexo. A explicação alternativa — de que a '
           'vantagem maior na frase seria leitura de traço de falante — está descartada, e o '
           'artigo pode afirmar o achado com o controle demográfico no texto.' % n)
elif pior == 0:
    ver = ('<span class="alert">A interação desaparece no regime mais estrito.</span> O que o '
           'Bloco 14 mediu não sobrevive ao controle de idade e sexo: a vantagem maior na '
           'frase era, em parte relevante, a frase revelando o falante. O artigo precisa ser '
           'reescrito em torno disto, que é um achado legítimo e mais interessante do que o '
           'anterior — a literatura da SVD mede idade sem saber.')
else:
    ver = ('A interação sobrevive em alguns regimes e não em todos (%s de %d modelos por '
           'regime). O controle enfraquece o efeito sem eliminá-lo: o artigo tem de reportar '
           'os três regimes lado a lado e afirmar o achado na versão controlada, não na '
           'original.' % (', '.join(str(x) for x in sv), n))
painel('Veredito',
       '<div class="kv">interação média — sem controle <b>%+.3f</b>%s</div>'
       '<div class="kv">linha de base só com demografia — %s</div>'
       '<div class="note" style="margin-top:14px">%s</div>'
       % (ref_med,
          ''.join(' &nbsp;·&nbsp; %s <b>%+.3f</b>' % (REGIMES[i][0], medias[i])
                  for i in range(len(REGIMES)) if medias[i] == medias[i]),
          ' · '.join('%s <b>%.3f</b>' % (tk, base_dem[tk]) for tk in TAREFAS),
          ver), pior < n)

HTML.append('</div></body></html>')
rel = spath('relatorio_bloco15.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))
json.dump({'maquina': '%s %s' % (platform.system(), platform.machine()),
           'pareamento_metadados': float(taxa_melhor),
           'idade_gap': {'%s|%s' % k: float(v) for k, v in gaps.items()},
           'base_demografica': {k: float(v) for k, v in base_dem.items()},
           'decodificacao': {'%s|%s' % k: [float(a), float(b)] for k, (a, b) in dec.items()},
           'regimes': [r[0] for r in REGIMES],
           'interacao_por_regime': {'%d|%s' % (i, ROTULO[t]): list(guarda[(i, t)][2])
                                    for i in range(len(REGIMES)) for t in EMBL
                                    if (i, t) in guarda},
           'interacao_bloco14': REF14},
          open(spath('T10_demografia.json'), 'w'), indent=1)
try: os.remove(PARCIAL)
except OSError: pass
print('─' * 64)
print('AUC só com idade+sexo: ' + ' · '.join('%s %.3f' % (tk, base_dem[tk]) for tk in TAREFAS))
for i, (nome_reg, _, _) in enumerate(REGIMES):
    if medias[i] == medias[i]:
        print('interação média · %-36s %+.4f  (Bloco 14: %+.4f)' % (nome_reg, medias[i], ref_med))
print('─' * 64)
print('relatório: %s' % rel)
print('✅ Bloco 15 completo')
