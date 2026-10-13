#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 14, para rodar na máquina local
#
# O Bloco 13 terminou no Colab e seus números estão na mão. O que
# se perdeu com o kernel foram os escores fora da dobra, e é deles
# que o Bloco 14 precisa. Este script os reconstrói e roda o teste
# de interação, sem Colab e sem Drive.
#
# É mais curto que o Bloco 13: a grade de sensibilidade (orçamento
# fixo em 25/50/100/138/200) não é refeita, porque essa tabela já
# está pronta. Sobra a seleção aninhada, que é o que o teste exige.
#
# COMO RODAR
#     python3 artigo2_bloco14_local.py
#     python3 artigo2_bloco14_local.py /caminho/da/pasta   (opcional)
#
# Sem argumento, ele procura os arquivos sozinho — inclusive nas
# pastas onde o Google Drive para computador costuma montar.
#
# O QUE PRECISA ESTAR NA PASTA  (10 arquivos, ~40 MB no total;
# nenhum áudio, nenhum NSP)
#     a2_index.pkl              a2_vowel_all_index.pkl
#     a2_egemaps_phrase.pkl     a2_egemaps_vowel_all.pkl
#     emb_hubert_vowagg_L4.npy      emb_hubert_layers_*_L4.npy
#     emb_wav2vec2pt_vowagg_L4.npy  emb_wav2vec2pt_layers_*_L4.npy
#     emb_wavlm_vowagg_L4.npy       emb_wavlm_layers_*_L4.npy
#
# SAÍDA
#     bloco14_relatorio.html   painéis, para abrir no navegador
#     a2_oof_aninhado.npz      escores, para não recalcular nunca mais
#     a2_oof_parcial.npz       checkpoint: se cair, retoma daqui
#     T9_interacao.json        números do teste
#
# Se uma execução for interrompida, rodar de novo retoma de onde
# parou — cada par modelo/tarefa é gravado assim que fecha.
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
OOF_NPZ, PARCIAL = spath('a2_oof_aninhado.npz'), spath('a2_oof_parcial.npz')

nucleos = os.cpu_count() or 1
# Com a saída redirecionada para arquivo, o progresso por dobra viraria
# centenas de linhas; nesse caso só a linha de conclusão é impressa.
TTY = sys.stdout.isatty()
print('─' * 64)
print('Artigo 2 · Bloco 14 · execução local')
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
    O, aucs, t1 = np.zeros((len(SEEDS), len(y))), [], time.time()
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
            p = ajusta(junta(projeta(E, tr, best), extra, tr), y, tr, te, s)
            O[si, te] = p; f.append(roc_auc_score(y[te], p))
            feito = si * NF + k + 1
            print('\r  %-26s dobra %2d/%d  %4ds' % (marcador, feito, len(SEEDS) * NF,
                                                    time.time() - t1), end='', flush=True)
        aucs.append(float(np.mean(f)))
    print('\r  %-26s pronto      %4ds   AUC %.3f'
          % (marcador, time.time() - t1, float(np.mean(aucs))))
    return media_oof(O), np.array(aucs)

# ─── checkpoint: nada é recalculado duas vezes ─────────────────
M, A = {}, {}
if os.path.exists(PARCIAL):
    try:
        z = np.load(PARCIAL, allow_pickle=True)
        for f in z.files:
            if f.startswith('m|'): M[tuple(f[2:].split('|'))] = z[f]
            elif f.startswith('a|'): A[tuple(f[2:].split('|'))] = z[f]
        if M: print('retomando: %d de %d itens já estavam calculados'
                    % (len(M), 2 * (1 + 2 * len(EMBL))))
    except Exception as e:
        print('checkpoint ilegível (%s); começando do zero' % e)

def grava_parcial():
    d = {}
    for k, v in M.items(): d['m|%s|%s' % k] = v
    for k, v in A.items(): d['a|%s|%s' % k] = v
    np.savez_compressed(PARCIAL, **d)

print('\nSeleção aninhada — %d dobras internas dentro de cada uma das %d x %d externas.'
      % (INNER_NF, len(SEEDS), NF))
t0 = time.time()
for tk in TAREFAS:
    y, g = Y[tk]; part = particoes(y, g)
    tarefas = [(('egemaps', tk), Xg[tk], NPCG_LIST, None, 'eGeMAPS / %s' % tk)]
    for t in EMBL:
        tarefas.append(((t, tk), EMB[t][tk], NPC_LIST, None, '%s / %s' % (ROTULO[t], tk)))
        tarefas.append(((t + '_fus', tk), EMB[t][tk], NPC_LIST, Xg[tk],
                        '%s + eGeMAPS / %s' % (ROTULO[t], tk)))
    for chave, E, npcs, extra, marcador in tarefas:
        if chave in M:
            print('  %-30s já estava pronto' % marcador); continue
        M[chave], A[chave] = aninhado(E, part, y, g, npcs, extra, marcador)
        grava_parcial()
print('\nseleção aninhada concluída em %d min' % round((time.time() - t0) / 60))

try:
    dump = {'%s|%s' % k: v for k, v in M.items()}
    for tk in TAREFAS:
        dump['y|%s' % tk] = np.asarray(Y[tk][0]); dump['g|%s' % tk] = np.asarray(Y[tk][1])
    np.savez_compressed(OOF_NPZ, **dump)
    print('escores gravados em %s' % OOF_NPZ)
except Exception as e:
    print('não consegui gravar os escores: %s' % e)

# ─── pareamento e reamostragem ─────────────────────────────────
sv, sf = Y['vogal'][1], Y['frase'][1]
comuns = np.intersect1d(np.unique(sv), np.unique(sf))
PAREADO = len(comuns) == len(np.unique(sv)) == len(np.unique(sf))
IV = {s: np.where(sv == s)[0] for s in comuns}
IF = {s: np.where(sf == s)[0] for s in comuns}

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

def interacao(a_v, b_v, a_f, b_f, B=B, seed=42):
    """Uma só reamostragem de falantes alimenta as duas tarefas, de
    modo que a diferença entre os dois contrastes sai pareada."""
    rng = np.random.default_rng(seed)
    yv, yf = Y['vogal'][0], Y['frase'][0]
    dv, df, dd = [], [], []
    for _ in range(B):
        smp = rng.choice(comuns, len(comuns), replace=True)
        jv = np.concatenate([IV[s] for s in smp])
        jf = np.concatenate([IF[s] for s in smp])
        if yv[jv].min() == yv[jv].max() or yf[jf].min() == yf[jf].max(): continue
        cv = roc_auc_score(yv[jv], a_v[jv]) - roc_auc_score(yv[jv], b_v[jv])
        cf = roc_auc_score(yf[jf], a_f[jf]) - roc_auc_score(yf[jf], b_f[jf])
        dv.append(cv); df.append(cf); dd.append(cf - cv)
    out = []
    for d in (np.array(dv), np.array(df), np.array(dd)):
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
        out.append((float(d.mean()), float(lo), float(hi), float(p)))
    return out

def bh(ps, q=0.05):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps)
    ok = ps[o] <= q * (np.arange(1, m + 1) / m)
    corte = np.max(np.where(ok)[0]) if ok.any() else -1
    r = np.zeros(m, bool)
    if corte >= 0: r[o[:corte + 1]] = True
    return r

# ─── painéis ───────────────────────────────────────────────────
_CSS_ = """
:root{color-scheme:dark}
body{background:#0c0d10;color:#e9ecef;margin:0;padding:28px 18px;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.wrap{max-width:1040px;margin:0 auto}
h1{color:#ff7a1a;font-size:17px;letter-spacing:.06em;text-transform:uppercase;margin:0 0 4px}
.sub{color:#9aa3ad;font-size:12px;margin-bottom:22px;line-height:1.6}
.svdp{background:#14161a;border-left:4px solid #ff7a1a;border-radius:6px;
padding:14px 18px;margin:12px 0}
.svdp h3{margin:0 0 12px;color:#ff7a1a;font-size:13px;letter-spacing:.08em;
text-transform:uppercase}
table{border-collapse:collapse;width:100%}
th{text-align:right;color:#ff9d52;border-bottom:1px solid #3a3f47;padding:6px 10px;
font-weight:600;font-size:13px}
th:first-child,td:first-child{text-align:left}
td{padding:5px 10px;border-bottom:1px solid #22262c;text-align:right;font-size:13px}
tr:last-child td{border-bottom:none}
.note{color:#9aa3ad;font-size:12px;margin-top:12px;line-height:1.55}
.kv{font-size:13px;line-height:1.8}.kv b{color:#ffd7b0}
.sig{color:#7ddf8f}.nsig{color:#9aa3ad}.alert{color:#ff6b6b}
.via{color:#ff9d52;font-size:12px;margin-bottom:10px}
@media(max-width:640px){td,th{padding:4px 6px;font-size:12px}}
"""
_SUB_ = ('execução local · %s %s · %d núcleos · %s'
         % (platform.system(), platform.machine(), nucleos,
            time.strftime('%d/%m/%Y %H:%M')))
HTML = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Artigo 2 · Bloco 14</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap">'
        '<h1>Artigo 2 · Bloco 14 · a interação entre representação e tarefa</h1>'
        '<div class="sub">' + _SUB_ + '</div>']

def painel(t, h): HTML.append('<div class="svdp"><h3>%s</h3>%s</div>' % (t, h))
def tabela(cols, rows):
    h = '<table><tr>' + ''.join('<th>%s</th>' % c for c in cols) + '</tr>'
    for r in rows: h += '<tr>' + ''.join('<td>%s</td>' % c for c in r) + '</tr>'
    return h + '</table>'
def cel(v):
    d, lo, hi, p = v
    return ('<span class="%s">%+.4f</span> [%+.4f, %+.4f]'
            % ('sig' if lo * hi > 0 else 'nsig', d, lo, hi))

# 0. esta máquina reproduz o Colab?
linhas, desvios = [], []
for tk in TAREFAS:
    for t in ['egemaps'] + EMBL:
        a = float(A[(t, tk)].mean()); r = REF_AUC.get((tk, t))
        dif = None if r is None else a - r
        if dif is not None: desvios.append(abs(dif))
        linhas.append([tk, ROTULO.get(t, 'eGeMAPS'), '%.3f' % a,
                       '%.3f' % r if r else '—',
                       '<span class="%s">%+.3f</span>'
                       % ('nsig' if abs(dif) <= 0.003 else 'alert', dif)
                       if dif is not None else '—'])
pior = max(desvios) if desvios else 0.0
painel('Esta máquina reproduz o Colab?',
       tabela(['Tarefa', 'Representação', 'AUC aqui', 'AUC no Colab', 'diferença'], linhas)
       + '<div class="note">Maior desvio: <b>%.4f</b>. Até cerca de 0,003 é aritmética de '
         'ponto flutuante — BLAS diferente, ordem de somas diferente — e não muda nenhuma '
         'conclusão. Acima disso, algo no protocolo divergiu e o resto deste relatório não '
         'deve ser usado.%s</div>'
       % (pior, '' if pior <= 0.003 else
          ' <span class="alert">É o caso aqui: confira se os arquivos de cache são os '
          'mesmos da rodada do Colab.</span>'))

# 0b. contrastes reproduzidos
linhas, res = [], []
for tk in TAREFAS:
    for t in EMBL:
        res.append((tk, t, 'embedding − eGeMAPS',
                    boot(M[(t, tk)], M[('egemaps', tk)], *Y[tk]), REF_CON.get((tk, t))))
    for t in EMBL:
        res.append((tk, t, 'fusão − embedding',
                    boot(M[(t + '_fus', tk)], M[(t, tk)], *Y[tk]), REF_FUS.get((tk, t))))
ok = bh([r[3][3] for r in res])
for (tk, t, qual, v, ref), s in zip(res, ok):
    linhas.append([tk, ROTULO[t], qual, cel(v), '%.4f' % v[3],
                   '<span class="%s">%s</span>' % (('sig', 'sim') if s else ('nsig', 'não')),
                   '%+.4f' % ref if ref is not None else '—'])
painel('T2 e T3 recalculadas aqui',
       tabela(['Tarefa', 'Modelo', 'Contraste', 'diferença e IC 95%', 'p',
               'sobrevive ao FDR', 'no Colab'], linhas)
       + '<div class="note">Bootstrap de %d reamostras por falante sobre os escores fora da '
         'dobra promediados entre as %d sementes. Benjamini-Hochberg a 5%% sobre as %d '
         'comparações. A última coluna é o valor da rodada no Colab, para conferência.</div>'
       % (B, len(SEEDS), len(res)))

via = ('<div class="via">subcorpus pareado: %d falantes nas duas tarefas</div>' % len(comuns)
       if PAREADO else '<div class="via"><span class="alert">os falantes não coincidem '
                       'entre as tarefas; o pareamento usa apenas os %d comuns</span></div>'
                       % len(comuns))

# 1. interação do embedding
linhas, guarda = [], {}
for t in EMBL:
    v, f, d = interacao(M[(t, 'vogal')], M[('egemaps', 'vogal')],
                        M[(t, 'frase')], M[('egemaps', 'frase')])
    guarda[('emb', t)] = (v, f, d)
    linhas.append([ROTULO[t], cel(v), cel(f), cel(d), '%.4f' % d[3]])
painel('Interação — a vantagem sobre o eGeMAPS depende da tarefa?',
       via + tabela(['Modelo', 'vogal: emb − eGeMAPS', 'frase: emb − eGeMAPS',
                     'frase − vogal', 'p'], linhas)
       + '<div class="note">Cada reamostra de falantes alimenta as duas tarefas ao mesmo '
         'tempo, então a terceira coluna é uma diferença pareada e não a subtração de dois '
         'intervalos independentes. <b>É esta coluna que é o achado do artigo.</b> Dizer que '
         'um contraste deu significativo e o outro não é uma comparação que não foi '
         'feita; esta foi.</div>')

# 2. interação da fusão
linhas = []
for t in EMBL:
    v, f, d = interacao(M[(t + '_fus', 'vogal')], M[(t, 'vogal')],
                        M[(t + '_fus', 'frase')], M[(t, 'frase')])
    guarda[('fus', t)] = (v, f, d)
    linhas.append([ROTULO[t], cel(v), cel(f), cel((-d[0], -d[2], -d[1], d[3])), '%.4f' % d[3]])
painel('Interação — os parâmetros acrescentam na vogal e não na frase?',
       tabela(['Modelo', 'vogal: fusão − emb', 'frase: fusão − emb',
               'vogal − frase', 'p'], linhas)
       + '<div class="note">Mesma reamostragem pareada. A afirmação da T3 é a terceira '
         'coluna. Com o orçamento aninhado o ganho na vogal caiu para cerca de metade do que '
         'era com %d componentes fixos, porque parte dele era o embedding truncado — o que '
         'sobra é o que este teste mede.</div>' % NPC)

# 3. o limite
tetos = [guarda[('emb', t)][0][2] for t in EMBL]
pisos = [guarda[('emb', t)][1][1] for t in EMBL]
linhas = [[ROTULO[t], '%+.4f' % guarda[('emb', t)][0][0],
           'até %+.4f' % guarda[('emb', t)][0][2],
           '%+.4f' % guarda[('emb', t)][1][0],
           'pelo menos %+.4f' % guarda[('emb', t)][1][1],
           '%.1f×' % (guarda[('emb', t)][1][1] / max(guarda[('emb', t)][0][2], 1e-9))]
          for t in EMBL]
painel('O limite — "não deu significativo" não é "é igual"',
       tabela(['Modelo', 'vogal (ponto)', 'vogal (teto do IC)', 'frase (ponto)',
               'frase (piso do IC)', 'piso da frase ÷ teto da vogal'], linhas)
       + '<div class="note">Na vogal a diferença não se distingue de zero, e o que os dados '
         'permitem afirmar não é igualdade: é que a vantagem, se existir, <b>não passa de '
         '%+.3f</b>. Na frase os dados garantem <b>pelo menos %+.3f</b>. É assim que a frase '
         'deve ser escrita no resumo: com o teto, não com a palavra "equivalente".</div>'
       % (max(tetos), min(pisos)))

# veredito
d_emb = [guarda[('emb', t)][2] for t in EMBL]
d_fus = [guarda[('fus', t)][2] for t in EMBL]
emb_ok = sum(1 for d in d_emb if d[1] * d[2] > 0 and d[0] > 0)
fus_ok = sum(1 for d in d_fus if d[1] * d[2] > 0 and d[0] < 0)
n = len(EMBL)
if emb_ok == n:
    v1 = ('A interação é significativa nos %d modelos: a vantagem do embedding sobre o '
          'eGeMAPS é <b>maior na frase que na vogal</b>, e a diferença tem intervalo '
          'próprio. O artigo tem o seu achado central medido, e não inferido de dois testes '
          'separados.' % n)
elif emb_ok:
    v1 = ('<span class="alert">A interação só é significativa em %d dos %d modelos.</span> '
          'A afirmação tem de ser feita por modelo, e não como propriedade das '
          'representações em geral.' % (emb_ok, n))
else:
    v1 = ('<span class="alert">A interação não é significativa em nenhum modelo.</span> Os '
          'dois contrastes caem em lados opostos do corte, mas a diferença entre eles não se '
          'distingue de zero — a tese, como está escrita, não se sustenta neste teste.')
if fus_ok == n:
    v2 = ('A interação da fusão também é significativa nos %d: os parâmetros acrescentam na '
          'vogal e não acrescentam na frase.' % n)
elif fus_ok:
    v2 = ('A interação da fusão é significativa em %d dos %d — a T3 é uma afirmação por '
          'modelo.' % (fus_ok, n))
else:
    v2 = ('A interação da fusão não se distingue de zero. O ganho na vogal existe, mas não '
          'se pode dizer que ele seja maior que o da frase.')
painel('Veredito',
       '<div class="kv">interação do embedding (frase − vogal) — %s</div>'
       '<div class="kv">interação da fusão (vogal − frase) — %s</div>'
       '<div class="note" style="margin-top:14px">%s %s</div>'
       % (' · '.join('%s <b>%+.3f</b>' % (ROTULO[t], guarda[('emb', t)][2][0]) for t in EMBL),
          ' · '.join('%s <b>%+.3f</b>' % (ROTULO[t], -guarda[('fus', t)][2][0]) for t in EMBL),
          v1, v2))

HTML.append('</div></body></html>')
rel = spath('bloco14_relatorio.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))
json.dump({'local': True, 'maquina': '%s %s' % (platform.system(), platform.machine()),
           'pareado': bool(PAREADO), 'n_falantes': int(len(comuns)), 'B': B,
           'maior_desvio_vs_colab': float(pior),
           'auc': {'%s|%s' % k: float(v.mean()) for k, v in A.items()},
           'interacao_embedding': {ROTULO[t]: {'vogal': guarda[('emb', t)][0],
                                               'frase': guarda[('emb', t)][1],
                                               'frase_menos_vogal': guarda[('emb', t)][2]}
                                   for t in EMBL},
           'interacao_fusao': {ROTULO[t]: {'vogal': guarda[('fus', t)][0],
                                           'frase': guarda[('fus', t)][1],
                                           'frase_menos_vogal': guarda[('fus', t)][2]}
                               for t in EMBL}},
          open(spath('T9_interacao.json'), 'w'), indent=1)
try: os.remove(PARCIAL)
except OSError: pass

print('─' * 64)
for t in EMBL:
    d = guarda[('emb', t)][2]
    print('interação %-12s frase − vogal  %+.4f  [%+.4f, %+.4f]  p=%.4f'
          % (ROTULO[t], d[0], d[1], d[2], d[3]))
print('─' * 64)
print('relatório: %s' % rel)
print('desvio máximo contra o Colab: %.4f' % pior)
print('✅ Bloco 14 completo')
