#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCOS 13 E 14 NUMA RODADA SÓ, na máquina local
#
# A execução anterior mostrou duas coisas. A primeira é que esta
# máquina reproduz o Colab: os desvios ficaram em 0,001 a 0,004. A
# segunda é que 0,004 não é pouco quando a seleção do orçamento é
# um argmax sobre cinco candidatos — basta uma dobra trocar de
# escolha para o número andar. E de fato dois vereditos trocaram
# entre as duas máquinas, ambos no wav2vec 2.0.
#
# Publicar T1 e T2 de uma máquina e o teste de interação de outra
# é um problema de submissão. Este script refaz TUDO numa rodada
# só — seleção de orçamento, T1, T2, T3, sensibilidade e as duas
# interações — de modo que todo número do artigo venha do mesmo
# lugar. Com os 20 núcleos daqui, leva uns 15 minutos.
#
# COMO RODAR
#     python artigo2_blocos13e14_local.py
#     python artigo2_blocos13e14_local.py C:\caminho\da\pasta   (opcional)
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
#     relatorio_blocos13e14.html   painéis, para abrir no navegador
#     a2_oof_aninhado.npz      escores, para não recalcular nunca mais
#     a2_oof_parcial.npz       checkpoint: se cair, retoma daqui
#     T8_T9_final.json         todos os números, para o texto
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
OOF_NPZ, PARCIAL = spath('a2_oof_final.npz'), spath('a2_parcial_final.npz')

nucleos = os.cpu_count() or 1
# Com a saída redirecionada para arquivo, o progresso por dobra viraria
# centenas de linhas; nesse caso só a linha de conclusão é impressa.
TTY = sys.stdout.isatty()
print('─' * 64)
print('Artigo 2 · Blocos 13 e 14 · rodada única, máquina local')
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


# ─── checkpoint: nada é recalculado duas vezes ─────────────────
M, A, ESC, SM, SA = {}, {}, {}, {}, {}
def _k(s): return tuple(s.split('|'))
if os.path.exists(PARCIAL):
    try:
        z = np.load(PARCIAL, allow_pickle=True)
        for f in z.files:
            p, resto = f.split('|', 1)
            if   p == 'm':  M[_k(resto)] = z[f]
            elif p == 'a':  A[_k(resto)] = z[f]
            elif p == 'e':  ESC[_k(resto)] = z[f]
            elif p == 'sm': SM[_k(resto)] = z[f]
            elif p == 'sa': SA[_k(resto)] = z[f]
        if M or SM:
            print('retomando: %d itens aninhados e %d de grade já calculados'
                  % (len(M), len(SM)))
    except Exception as e:
        print('checkpoint ilegível (%s); começando do zero' % e)

def grava_parcial():
    d = {}
    for pre, dic in (('m', M), ('a', A), ('e', ESC), ('sm', SM), ('sa', SA)):
        for k, v in dic.items(): d['%s|%s' % (pre, '|'.join(k))] = v
    np.savez_compressed(PARCIAL, **d)

# ═══ parte 1 — seleção aninhada ════════════════════════════════
print('\nSeleção aninhada — %d dobras internas dentro de cada uma das %d x %d externas.'
      % (INNER_NF, len(SEEDS), NF))
t0 = time.time()
PART = {}
for tk in TAREFAS:
    y, g = Y[tk]; PART[tk] = particoes(y, g)
    fila = [(('egemaps', tk), Xg[tk], NPCG_LIST, None, 'eGeMAPS / %s' % tk)]
    for t in EMBL:
        fila.append(((t, tk), EMB[t][tk], NPC_LIST, None, '%s / %s' % (ROTULO[t], tk)))
        fila.append(((t + '_fus', tk), EMB[t][tk], NPC_LIST, Xg[tk],
                     '%s + eGeMAPS / %s' % (ROTULO[t], tk)))
    for chave, E, npcs, extra, marcador in fila:
        if chave in M:
            print('  %-30s já estava pronto' % marcador); continue
        M[chave], A[chave], ESC[chave] = aninhado(E, PART[tk], y, g, npcs, extra, marcador)
        grava_parcial()

# ═══ parte 2 — grade de orçamento fixo ═════════════════════════
print('\nGrade de orçamento fixo — %s componentes, sem validação interna.'
      % ', '.join(str(n) for n in NPC_LIST))
for tk in TAREFAS:
    y = Y[tk][0]
    chave = ('egemaps', tk, str(NG), 'sozinho')
    if chave not in SM:
        SM[chave], SA[chave] = avalia_fixo(Xg[tk], PART[tk], y, NG, None,
                                           'eGeMAPS %d / %s' % (NG, tk))
        grava_parcial()
    for t in EMBL:
        pend = [n for n in NPC_LIST if (t, tk, str(n), 'sozinho') not in SM]
        if not pend:
            print('  %-30s já estava pronto' % ('%s / %s' % (ROTULO[t], tk))); continue
        t1 = time.time()
        for n in NPC_LIST:
            for tipo, extra in (('sozinho', None), ('fusão', Xg[tk])):
                ch = (t, tk, str(n), tipo)
                if ch in SM: continue
                SM[ch], SA[ch] = avalia_fixo(EMB[t][tk], PART[tk], y, n, extra)
        grava_parcial()
        print('  %-30s pronto      %4ds' % ('%s / %s' % (ROTULO[t], tk), time.time() - t1),
              flush=True)
print('\ntudo calculado em %d min' % round((time.time() - t0) / 60))

try:
    dump = {'%s|%s' % k: v for k, v in M.items()}
    for tk in TAREFAS:
        dump['y|%s' % tk] = np.asarray(Y[tk][0]); dump['g|%s' % tk] = np.asarray(Y[tk][1])
    np.savez_compressed(OOF_NPZ, **dump)
except Exception as e:
    print('não consegui gravar os escores: %s' % e)

# ─── reamostragem ──────────────────────────────────────────────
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
        dv.append(roc_auc_score(yv[jv], a_v[jv]) - roc_auc_score(yv[jv], b_v[jv]))
        df.append(roc_auc_score(yf[jf], a_f[jf]) - roc_auc_score(yf[jf], b_f[jf]))
        dd.append(df[-1] - dv[-1])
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

print('reamostragem: %d por contraste, %d falantes' % (B, len(comuns)))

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
.esc{color:#ffd7b0;font-weight:700}
.via{color:#ff9d52;font-size:12px;margin-bottom:10px}
@media(max-width:640px){td,th{padding:4px 6px;font-size:12px}}
"""
HTML = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Artigo 2 · Blocos 13 e 14</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap">'
        '<h1>Artigo 2 · orçamento aninhado e interação · rodada única</h1>'
        '<div class="sub">' +
        ('%s %s · %d núcleos · numpy %s · scikit-learn %s · %s'
         % (platform.system(), platform.machine(), nucleos, np.__version__,
            __import__('sklearn').__version__, time.strftime('%d/%m/%Y %H:%M'))) +
        '<br>Todos os números desta página vêm desta mesma execução. '
        'É o conjunto que deve ir para o artigo.</div>']
def painel(t, h): HTML.append('<div class="svdp"><h3>%s</h3>%s</div>' % (t, h))
def tabela(cols, rows):
    h = '<table><tr>' + ''.join('<th>%s</th>' % c for c in cols) + '</tr>'
    for r in rows: h += '<tr>' + ''.join('<td>%s</td>' % c for c in r) + '</tr>'
    return h + '</table>'
def cel(v):
    d, lo, hi, p = v
    return ('<span class="%s">%+.4f</span> [%+.4f, %+.4f]'
            % ('sig' if lo * hi > 0 else 'nsig', d, lo, hi))

# 1. orçamento escolhido
COLS = sorted(set(NPC_LIST) | set(NPCG_LIST))
linhas, aparou = [], False
for tk in TAREFAS:
    for t in EMBL + ['egemaps']:
        for tipo, ch in (('sozinho', (t, tk)), ('fusão', (t + '_fus', tk))):
            if ch not in ESC: continue
            e = np.asarray(ESC[ch])
            lista = NPCG_LIST if t == 'egemaps' else NPC_LIST
            cels = ['%d%%' % round(100 * (e == n).mean()) if (e == n).any() else '—'
                    for n in COLS]
            fora = ~np.isin(e, lista)
            if fora.any(): aparou = True
            cels.append('%d%%' % round(100 * fora.mean()) if fora.any() else '—')
            linhas.append([tk, ROTULO.get(t, 'eGeMAPS'), tipo,
                           '<span class="esc">%d</span>' % int(np.median(e))] + cels)
painel('Que orçamento a validação interna escolheu',
       tabela(['Tarefa', 'Representação', 'Entrada', 'mediana']
              + ['%d' % n for n in COLS] + ['aparado'], linhas)
       + '<div class="note">Percentual das %d dobras externas em que cada orçamento foi '
         'escolhido; as linhas somam 100%%. Os candidatos do embedding são %s e os do '
         'eGeMAPS %s — e %d componentes equivale aos %d parâmetros crus, porque a PCA '
         'completa é só uma rotação e a regressão com penalidade L2 é invariante a rotação. '
         'É o que responde à objeção de que apenas um lado teria sido ajustado.%s</div>'
       % (len(SEEDS) * NF, ', '.join(map(str, NPC_LIST)), ', '.join(map(str, NPCG_LIST)),
          NG, NG, ' <b>Aparado</b> é a fração de dobras em que o orçamento não coube no '
          'treino e foi reduzido ao teto.' if aparou else ''))

# 2. T1
linhas = []
for tk in TAREFAS:
    for t in ['egemaps'] + EMBL:
        a = A[(t, tk)]
        fixo = SA[('egemaps', tk, str(NG), 'sozinho')] if t == 'egemaps' \
               else SA[(t, tk, str(NPC), 'sozinho')]
        linhas.append([tk, ROTULO.get(t, 'eGeMAPS'),
                       '%.3f ± %.3f' % (a.mean(), a.std()),
                       '%.3f' % roc_auc_score(Y[tk][0], M[(t, tk)]),
                       '%.3f' % fixo.mean(), '%+.3f' % (a.mean() - fixo.mean())])
painel('T1 — desempenho com o orçamento escolhido dentro do treino',
       tabela(['Tarefa', 'Representação', 'AUC (média das dobras)', 'AUC (agrupada)',
               'AUC com orçamento fixo', 'diferença'], linhas)
       + '<div class="note">A primeira coluna de AUC é a média das dobras sobre %d sementes. '
         'A segunda é calculada de uma vez sobre os escores fora da dobra promediados entre '
         'as sementes — é a quantidade sobre a qual o bootstrap roda, e é ela que deve '
         'acompanhar os intervalos. A coluna de orçamento fixo usa %d componentes para os '
         'embeddings e os %d parâmetros crus para o eGeMAPS: é o protocolo anterior, aqui '
         'apenas para mostrar o tamanho do efeito da escolha.</div>' % (len(SEEDS), NPC, NG))

# 3. T2 e T3
comp = []
for tk in TAREFAS:
    for t in EMBL: comp.append((tk, t, 'embedding − eGeMAPS', (t, tk), ('egemaps', tk)))
for tk in TAREFAS:
    for t in EMBL: comp.append((tk, t, 'fusão − embedding', (t + '_fus', tk), (t, tk)))
res = [(tk, t, q, boot(M[a], M[b], *Y[tk])) for tk, t, q, a, b in comp]
ok = bh([r[3][3] for r in res])
linhas = [[tk, ROTULO[t], q, cel(v), '%.4f' % v[3],
           '<span class="%s">%s</span>' % (('sig', 'sim') if s else ('nsig', 'não'))]
          for (tk, t, q, v), s in zip(res, ok)]
painel('T2 e T3 — contrastes dentro de cada tarefa',
       tabela(['Tarefa', 'Modelo', 'Contraste', 'diferença e IC 95%', 'p',
               'sobrevive ao FDR'], linhas)
       + '<div class="note">Bootstrap de %d reamostras por falante sobre os escores fora da '
         'dobra promediados entre as %d sementes: ponto e intervalo vêm do mesmo estimador. '
         'Benjamini-Hochberg a 5%% sobre as %d comparações.</div>' % (B, len(SEEDS), len(res)))

# 4. sensibilidade
linhas = []
for tk in TAREFAS:
    og = SM[('egemaps', tk, str(NG), 'sozinho')]
    for t in EMBL:
        cels = []
        for n in NPC_LIST:
            d, lo, hi, _ = boot(SM[(t, tk, str(n), 'sozinho')], og, *Y[tk])
            cels.append('<span class="%s">%+.3f</span>'
                        % ('sig' if lo * hi > 0 else 'nsig', d))
        d, lo, hi, _ = boot(M[(t, tk)], og, *Y[tk])
        cels.append('<span class="%s">%+.3f</span>' % ('sig' if lo * hi > 0 else 'nsig', d))
        linhas.append([tk, ROTULO[t]] + cels)
painel('Sensibilidade — embedding menos eGeMAPS em cada orçamento',
       tabela(['Tarefa', 'Modelo'] + ['%d comp.' % n for n in NPC_LIST] + ['aninhado'], linhas)
       + '<div class="note">Verde quando o intervalo de 95% não cruza zero. A linha da frase '
         'deve manter sinal e magnitude ao longo de toda a faixa: é o que mostra que a '
         'assimetria entre tarefas não depende do orçamento. Se a linha da vogal trocar de '
         'sinal dentro da faixa, a afirmação sobre a vogal tem de ser feita no orçamento '
         'aninhado e a faixa inteira tem de ser reportada.</div>')

via = ('<div class="via">subcorpus pareado: %d falantes nas duas tarefas</div>' % len(comuns)
       if PAREADO else '<div class="via"><span class="alert">os falantes não coincidem entre '
                       'as tarefas; o pareamento usa os %d comuns</span></div>' % len(comuns))

# 5. interação do embedding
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
         'intervalos independentes. <b>É esta coluna que é o achado do artigo.</b></div>')

# 6. interação da fusão
linhas = []
for t in EMBL:
    v, f, d = interacao(M[(t + '_fus', 'vogal')], M[(t, 'vogal')],
                        M[(t + '_fus', 'frase')], M[(t, 'frase')])
    guarda[('fus', t)] = (v, f, d)
    linhas.append([ROTULO[t], cel(v), cel(f), cel((-d[0], -d[2], -d[1], d[3])), '%.4f' % d[3]])
painel('Interação — os parâmetros acrescentam na vogal e não na frase?',
       tabela(['Modelo', 'vogal: fusão − emb', 'frase: fusão − emb', 'vogal − frase', 'p'],
              linhas)
       + '<div class="note">Mesma reamostragem pareada. <b>A T3 deve ser reportada por esta '
         'coluna, e não pelos dois testes por tarefa</b>: o contraste dentro da vogal é '
         'pequeno e fica perto do corte em pelo menos um modelo, enquanto a interação é o '
         'que a afirmação realmente diz.</div>')

# 7. o limite
linhas = [[ROTULO[t], '%+.4f' % guarda[('emb', t)][0][0],
           'até %+.4f' % guarda[('emb', t)][0][2],
           '%+.4f' % guarda[('emb', t)][1][0],
           'pelo menos %+.4f' % guarda[('emb', t)][1][1],
           '%+.4f' % guarda[('emb', t)][2][1]] for t in EMBL]
painel('O limite — "não deu significativo" não é "é igual"',
       tabela(['Modelo', 'vogal (ponto)', 'vogal (teto do IC)', 'frase (ponto)',
               'frase (piso do IC)', 'interação: piso do IC'], linhas)
       + '<div class="note">Na vogal a diferença não se distingue de zero, e o que os dados '
         'permitem afirmar não é igualdade: é que a vantagem, se existir, não passa de '
         '<b>%+.3f</b>. A última coluna é o piso do intervalo da interação, e é o número mais '
         'forte disponível: a vantagem na frase excede a da vogal em <b>pelo menos '
         '%+.3f</b>. É com ele que o resumo deve ser escrito, não com a palavra '
         '"equivalente".</div>'
       % (max(guarda[('emb', t)][0][2] for t in EMBL),
          min(guarda[('emb', t)][2][1] for t in EMBL)))

# veredito
d_emb = [guarda[('emb', t)][2] for t in EMBL]
d_fus = [guarda[('fus', t)][2] for t in EMBL]
emb_ok = sum(1 for d in d_emb if d[1] * d[2] > 0 and d[0] > 0)
fus_ok = sum(1 for d in d_fus if d[1] * d[2] > 0 and d[0] < 0)
n = len(EMBL)
v1 = (('A interação é significativa nos %d modelos: a vantagem do embedding sobre o eGeMAPS '
       'é <b>maior na frase que na vogal</b>, com intervalo próprio. O achado central do '
       'artigo está medido, e não inferido de dois testes separados.' % n) if emb_ok == n else
      ('<span class="alert">A interação só é significativa em %d dos %d modelos.</span> A '
       'afirmação tem de ser feita por modelo.' % (emb_ok, n)) if emb_ok else
      ('<span class="alert">A interação não é significativa em nenhum modelo.</span> A tese, '
       'como está escrita, não se sustenta neste teste.'))
v2 = (('A interação da fusão também é significativa nos %d: os parâmetros acrescentam na '
       'vogal e não acrescentam na frase.' % n) if fus_ok == n else
      ('A interação da fusão é significativa em %d dos %d.' % (fus_ok, n)) if fus_ok else
      ('A interação da fusão não se distingue de zero.'))
painel('Veredito',
       '<div class="kv">interação do embedding (frase − vogal) — %s</div>'
       '<div class="kv">interação da fusão (vogal − frase) — %s</div>'
       '<div class="note" style="margin-top:14px">%s %s</div>'
       % (' · '.join('%s <b>%+.3f</b>' % (ROTULO[t], guarda[('emb', t)][2][0]) for t in EMBL),
          ' · '.join('%s <b>%+.3f</b>' % (ROTULO[t], -guarda[('fus', t)][2][0]) for t in EMBL),
          v1, v2))

HTML.append('</div></body></html>')
rel = spath('relatorio_blocos13e14.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))
json.dump({'maquina': '%s %s' % (platform.system(), platform.machine()),
           'numpy': np.__version__, 'sklearn': __import__('sklearn').__version__,
           'pareado': bool(PAREADO), 'n_falantes': int(len(comuns)), 'B': B,
           'seeds': SEEDS, 'nf': NF, 'inner_nf': INNER_NF, 'npc_list': NPC_LIST,
           'auc_aninhado': {'%s|%s' % k: [float(v.mean()), float(v.std())]
                            for k, v in A.items()},
           'orcamento_mediano': {'%s|%s' % k: int(np.median(v)) for k, v in ESC.items()},
           'contrastes': [[tk, ROTULO[t], q] + list(v) for tk, t, q, v in res],
           'interacao_embedding': {ROTULO[t]: {'vogal': guarda[('emb', t)][0],
                                               'frase': guarda[('emb', t)][1],
                                               'frase_menos_vogal': guarda[('emb', t)][2]}
                                   for t in EMBL},
           'interacao_fusao': {ROTULO[t]: {'vogal': guarda[('fus', t)][0],
                                           'frase': guarda[('fus', t)][1],
                                           'frase_menos_vogal': guarda[('fus', t)][2]}
                               for t in EMBL}},
          open(spath('T8_T9_final.json'), 'w'), indent=1)
try: os.remove(PARCIAL)
except OSError: pass

print('─' * 64)
for t in EMBL:
    d = guarda[('emb', t)][2]
    print('interação %-12s frase − vogal  %+.4f  [%+.4f, %+.4f]  p=%.4f'
          % (ROTULO[t], d[0], d[1], d[2], d[3]))
print('─' * 64)
print('relatório: %s' % rel)
print('✅ Blocos 13 e 14 completos, numa rodada só')
