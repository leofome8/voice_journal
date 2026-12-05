#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ═══════════════════════════════════════════════════════════════
#  BLOCO 23 — experimentos pedidos pelo Revisor 1 (JVOICE-D-26-02004)
#
#  A. Por que 235 sessões saudáveis ficaram fora do subcorpus pareado
#     (869 no banco, 634 no índice) e se elas diferem em idade, sexo
#     e data de gravação.
#  B. PERÍODO DE GRAVAÇÃO como confundidor além de idade e sexo.
#     Na SVD, 61% das sessões saudáveis são de 1997-1998 e as
#     patológicas se espalham até 2004. Mede a AUC da data sozinha,
#     de idade+sexo+data, e refaz a Tabela S7 com a data entre as
#     covariáveis: a acústica ainda acrescenta algo depois de idade,
#     sexo E período?
#  C. IDADE POR GRUPO. Prevê a idade dentro dos saudáveis, dentro dos
#     patológicos e no conjunto, com R² e erro absoluto médio em anos.
#     Inclui o diagnóstico do R² negativo do eGeMAPS na vogal.
#  D. /a/ EM PITCH HABITUAL (protocolo Patel et al., 2018). Diz qual
#     vogal é a "uma gravação" do índice (pergunta do revisor sobre a
#     Tabela S8) e classifica só com /a/ normal.
#  E. DURAÇÃO DA FRASE E TAXA DE FALA. AUC da duração e dos descritores
#     de ritmo do eGeMAPS, correlação com a idade em cada grupo, e o
#     contraste embedding − eGeMAPS com a duração entrando dos dois
#     lados (é o "controle por duração" que o texto não descrevia).
#
#  Protocolo idêntico ao do artigo: 5 sementes × 5 dobras agrupadas
#  por FALANTE (talkerid), PCA com nº de componentes escolhido em CV
#  interna também agrupada, regressão logística L2 balanceada, escores
#  em posto médio entre sementes, bootstrap de 2000 falantes.
#
#  Precisa, na mesma pasta (ou passe a pasta como argumento):
#     svd_information.csv   a2_index.pkl   a2_vowel_all_index.pkl
#     a2_egemaps_phrase.pkl a2_egemaps_vowel_all.pkl
#     emb_<modelo>_vowagg_L4.npy   emb_<modelo>_layers_*_L4.npy
#  Os áudios só são usados, se existirem no disco, para a parte A
#  (quais tarefas cada sessão excluída tem) e para a duração na parte E.
#
#  Uso, no Anaconda Prompt:
#      conda activate svd
#      cd C:\caminho\da\pasta
#      python artigo2_bloco23_revisor.py
#  ou  python artigo2_bloco23_revisor.py C:\caminho\da\pasta
#  Opcional: --audio C:\pasta\dos\wav  (se os áudios estiverem noutro lugar)
#
#  CUSTO: a parte B refaz 28 ajustes aninhados. Em 24 núcleos, algo
#  entre 15 e 30 min. Cada parte grava o seu CSV ao terminar.
# ═══════════════════════════════════════════════════════════════
import os, sys, re, glob, time, platform, html as _html
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from joblib import Parallel, delayed

B_BOOT, FOLDS, INNER = 2000, 5, 5
SEEDS = [42, 7, 101, 2024, 31337]
MODELOS = ['hubert', 'wav2vec2pt', 'wavlm']
NOME = {'egemaps': 'eGeMAPS', 'hubert': 'HuBERT', 'wav2vec2pt': 'wav2vec 2.0',
        'wavlm': 'WavLM', 'hubert+egemaps': 'HuBERT + eGeMAPS',
        'wav2vec2pt+egemaps': 'wav2vec 2.0 + eGeMAPS', 'wavlm+egemaps': 'WavLM + eGeMAPS'}
TAREFA_EN = {'vogal': 'Vowel', 'frase': 'Sentence'}
CAND_EMB, CAND_EG = [25, 50, 100, 138, 200], [25, 50, 88]
LR = dict(max_iter=3000, C=1.0, class_weight='balanced')
ALPHAS = np.logspace(-2, 4, 13)
DATA0 = pd.Timestamp('1997-11-20')

# Tabela S7 do manuscrito, para conferir se a parte B reproduz o artigo
REF_S7 = {('vogal', 'egemaps'): .904, ('vogal', 'hubert'): .916,
          ('vogal', 'wav2vec2pt'): .900, ('vogal', 'wavlm'): .901,
          ('vogal', 'hubert+egemaps'): .921, ('vogal', 'wav2vec2pt+egemaps'): .904,
          ('vogal', 'wavlm+egemaps'): .909,
          ('frase', 'egemaps'): .896, ('frase', 'hubert'): .920,
          ('frase', 'wav2vec2pt'): .925, ('frase', 'wavlm'): .922,
          ('frase', 'hubert+egemaps'): .915, ('frase', 'wav2vec2pt+egemaps'): .916,
          ('frase', 'wavlm+egemaps'): .913}

# descritores de ritmo e de voz do eGeMAPSv02 usados nas partes C e E
RITMO = ['loudnessPeaksPerSec', 'VoicedSegmentsPerSec', 'MeanVoicedSegmentLengthSec',
         'StddevVoicedSegmentLengthSec', 'MeanUnvoicedSegmentLength',
         'StddevUnvoicedSegmentLength']
VOZ = {'F0 (semitons)': 'F0semitoneFrom27.5Hz_sma3nz_amean',
       'jitter': 'jitterLocal_sma3nz_amean',
       'shimmer (dB)': 'shimmerLocaldB_sma3nz_amean',
       'HNR': 'HNRdBACF_sma3nz_amean'}

if os.environ.get('B23_RAPIDO'):          # só para teste de fumaça
    B_BOOT, SEEDS = 100, SEEDS[:2]

ARGV = sys.argv[1:]
AUDIO_ARG = None
if '--audio' in ARGV:
    i = ARGV.index('--audio')
    AUDIO_ARG = ARGV[i + 1] if i + 1 < len(ARGV) else None
    ARGV = ARGV[:i] + ARGV[i + 2:]
PASTA_ARG = ARGV[0] if ARGV else None


# ──────────────────────────── arquivos ──────────────────────────────────────
def acha_todos(nome):
    c, vistos, achados = [], set(), []
    if PASTA_ARG:
        c.append(PASTA_ARG)
    c += [os.getcwd(), os.path.join(os.getcwd(), 'svd_cache'),
          os.path.join(os.getcwd(), 'artigo2'),
          os.path.join(os.getcwd(), 'artigo2', 'svd_cache')]
    for d in c:
        p = os.path.join(d, nome)
        if os.path.exists(p):
            r = os.path.realpath(p)
            if r not in vistos:
                vistos.add(r); achados.append(p)
    if achados:
        return achados
    for raiz, dirs, arqs in os.walk(os.path.expanduser('~')):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in
                   ('AppData', 'Library', 'node_modules', 'site-packages', 'anaconda3')]
        if nome in arqs:
            p = os.path.join(raiz, nome); r = os.path.realpath(p)
            if r not in vistos:
                vistos.add(r); achados.append(p)
    return achados


def le_csv(p):
    for enc in ('utf-8', 'utf-8-sig', 'latin-1'):
        try:
            return pd.read_csv(p, index_col=0, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, index_col=0)


def so_digitos(v):
    d = ''.join(ch for ch in str(v) if ch.isdigit())
    return int(d) if d else -1


def base_wav(v):
    return os.path.basename(str(v).replace('\\', '/'))


# ──────────────────────────── estatística ───────────────────────────────────
def rk(v):
    return rankdata(v) / len(v)


def auc(s, y):
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    if not len(ip) or not len(ineg):
        return float('nan')
    r = rankdata(np.concatenate([s[ip], s[ineg]]))
    return (r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2.0) / (len(ip) * len(ineg))


def ic_auc(s, y, g, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    fal = np.unique(g); por = {f: np.where(g == f)[0] for f in fal}
    out = []
    for _ in range(B):
        ii = np.concatenate([por[f] for f in rng.choice(fal, len(fal), replace=True)])
        a = auc(s[ii], y[ii])
        if a == a:
            out.append(a)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def ic_dif(sa, sb, y, g, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    fal = np.unique(g); por = {f: np.where(g == f)[0] for f in fal}
    d = []
    for _ in range(B):
        ii = np.concatenate([por[f] for f in rng.choice(fal, len(fal), replace=True)])
        a, b = auc(sa[ii], y[ii]), auc(sb[ii], y[ii])
        if a == a and b == b:
            d.append(a - b)
    d = np.asarray(d)
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / len(d))
    return float(auc(sa, y) - auc(sb, y)), float(np.percentile(d, 2.5)), \
        float(np.percentile(d, 97.5)), float(p)


def bh(ps, q=0.05):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps)
    ok = ps[o] <= q * (np.arange(1, m + 1) / m)
    r = np.zeros(m, bool)
    if ok.any():
        r[o[:np.max(np.where(ok)[0]) + 1]] = True
    return r


def limpa(X):
    X = np.asarray(X, float)
    with np.errstate(all='ignore'):
        med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isfinite(X), X, med)


# ─────────────── sonda: padronização → PCA → (+ covariáveis) → LR ───────────
def _ajusta(X, C, y, tr, k):
    partes, est = [], {}
    if X is not None:
        sx = StandardScaler().fit(X[tr])
        kk = int(min(k, X.shape[1], len(tr) - 1))
        pc = PCA(n_components=kk, random_state=0).fit(sx.transform(X[tr]))
        est['x'] = (sx, pc)
    if C is not None:
        est['c'] = StandardScaler().fit(C[tr])
    return est


def _transf(est, X, C, ii):
    partes = []
    if 'x' in est:
        sx, pc = est['x']; partes.append(pc.transform(sx.transform(X[ii])))
    if 'c' in est:
        partes.append(est['c'].transform(C[ii]))
    return np.hstack(partes)


def _fit_pred(X, C, y, tr, te, k):
    est = _ajusta(X, C, y, tr, k)
    m = LogisticRegression(**LR).fit(_transf(est, X, C, tr), y[tr])
    return m.predict_proba(_transf(est, X, C, te))[:, 1]


def _uma_dobra(X, C, y, g, tr, te, cands, seed):
    if X is None or len(cands) == 1:
        k = cands[0] if cands else 0
    else:
        cv = StratifiedGroupKFold(n_splits=INNER, shuffle=True, random_state=seed)
        notas = {k: [] for k in cands}
        for itr, ite in cv.split(tr, y[tr], groups=g[tr]):
            a, b = tr[itr], tr[ite]
            for k in cands:
                notas[k].append(auc(_fit_pred(X, C, y, a, b, k), y[b]))
        k = max(cands, key=lambda c: (np.nanmean(notas[c]), -c))
    return te, _fit_pred(X, C, y, tr, te, k), k


def sonda(X, C, y, g, cands=None):
    """Escore OOF (posto médio entre sementes), AUC agrupada e componentes
    escolhidos. X = representação (vai para PCA); C = covariáveis cruas."""
    if X is not None:
        lim = min(X.shape[1], int(len(y) * 0.8) - 1)
        cands = sorted({min(c, lim) for c in (cands or CAND_EMB)})
    else:
        cands = [0]
    tarefas = []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(np.zeros(len(y)), y, groups=g):
            tarefas.append((seed, tr, te))
    res = Parallel(n_jobs=-1)(delayed(_uma_dobra)(X, C, y, g, tr, te, cands, seed)
                              for seed, tr, te in tarefas)
    O = {s: np.zeros(len(y)) for s in SEEDS}; ks = []
    for (seed, _, _), (te, p, k) in zip(tarefas, res):
        O[seed][te] = p; ks.append(k)
    s = np.mean([rk(O[sd]) for sd in SEEDS], axis=0)
    return s, auc(s, y), ks


def regressao_idade(X, idade, g):
    """Idade fora da dobra: padronização → PCA(≤100) → RidgeCV. Média das
    previsões entre sementes. Devolve R², MAE, MAE de prever a média."""
    prev = np.zeros(len(idade)); base = np.zeros(len(idade))
    for seed in SEEDS:
        ordem = np.random.default_rng(seed).permutation(np.unique(g))
        mapa = {f: i % FOLDS for i, f in enumerate(ordem)}
        dob = np.array([mapa[f] for f in g])
        for f in range(FOLDS):
            tr, te = np.where(dob != f)[0], np.where(dob == f)[0]
            sx = StandardScaler().fit(X[tr])
            kk = int(min(100, X.shape[1], len(tr) - 1))
            pc = PCA(n_components=kk, random_state=0).fit(sx.transform(X[tr]))
            m = RidgeCV(alphas=ALPHAS).fit(pc.transform(sx.transform(X[tr])), idade[tr])
            prev[te] += m.predict(pc.transform(sx.transform(X[te]))) / len(SEEDS)
            base[te] += idade[tr].mean() / len(SEEDS)
    r2 = 1 - np.sum((idade - prev) ** 2) / np.sum((idade - idade.mean()) ** 2)
    return float(r2), float(np.mean(np.abs(idade - prev))), \
        float(np.mean(np.abs(idade - base))), float(spearmanr(idade, prev)[0])


def f3(v):
    return 'n/d' if v is None or v != v else '%.3f' % v


def fic(a, b):
    return '[%.3f, %.3f]' % (a, b)


def fdif(d, a, b):
    return '%+.3f [%+.3f, %+.3f]' % (d, a, b)


def secao(t):
    print('\n' + '─' * 68 + '\n' + t + '\n' + '─' * 68, flush=True)


# ═══════════════════════════════ principal ══════════════════════════════════
def main():
    t0 = time.time()
    print('=' * 68)
    print('BLOCO 23 — experimentos do Revisor 1')
    print('=' * 68)

    # ── metadados ───────────────────────────────────────────────────────────
    pm = acha_todos('svd_information.csv')
    if not pm:
        print('Não achei svd_information.csv. Passe a pasta como argumento.'); sys.exit(1)
    META = le_csv(pm[0])
    META = META.dropna(subset=['talkerid']).drop_duplicates('sessionid').copy()
    META['sessionid'] = META.sessionid.astype(int)
    META['label'] = (META.sessiontype == 'p').astype(int)
    META['data'] = pd.to_datetime(META.sessiondate, errors='coerce')
    META['anos'] = (META.data - DATA0).dt.days / 365.25
    META['ano'] = META.data.dt.year
    MM = META.set_index('sessionid')

    # ── índice e caches ─────────────────────────────────────────────────────
    cands = acha_todos('a2_index.pkl')
    idx, DIR = None, None
    for p in cands:
        try:
            d = pd.read_pickle(p)
        except Exception:
            continue
        if {'task', 'label'} <= set(d.columns):
            idx, DIR = d.copy(), os.path.dirname(os.path.abspath(p))
            if glob.glob(os.path.join(DIR, 'emb_*_L4.npy')):
                break
    if idx is None:
        print('Não achei a2_index.pkl. Passe a pasta como argumento.'); sys.exit(1)
    SAIDA = os.path.join(DIR, 'artigo2_saida'); os.makedirs(SAIDA, exist_ok=True)
    sp = lambda n: os.path.join(SAIDA, n)
    dp = lambda n: os.path.join(DIR, n)
    print('dados   : %s\nsaída   : %s' % (DIR, SAIDA))
    print('máquina : %s · %d núcleos · sklearn %s · pandas %s'
          % (platform.system(), os.cpu_count() or 1,
             __import__('sklearn').__version__, pd.__version__))

    # identificação da sessão, como no Bloco 22
    ses = set(MM.index); melhor, conc = None, -1
    opc = {}
    if 'speaker_id' in idx.columns:
        opc['speaker_id'] = np.array([so_digitos(v) for v in idx.speaker_id.values])
    if 'wav' in idx.columns:
        opc['wav'] = np.array([so_digitos(base_wav(w).split('-')[0]) for w in idx.wav.values])
    for nome, v in opc.items():
        dentro = np.isin(v, list(ses))
        if dentro.any():
            c = float(np.mean(MM.label.reindex(v).values[dentro] == idx.label.values[dentro]))
            if c > conc:
                melhor, conc = v, c
    if melhor is None or conc < 0.999:
        print('PARE. Não consegui ligar o índice aos metadados (%.1f%%).' % (100 * conc))
        sys.exit(1)
    idx['sessionid'] = melhor
    for c in ('talkerid', 'talkersex', 'talkerage', 'anos', 'ano', 'pathologies'):
        idx[c] = MM[c].reindex(idx.sessionid).values
    mv, mp = (idx.task == 'vowel').values, (idx.task == 'phrase').values
    IV, IP = idx[mv].reset_index(drop=True), idx[mp].reset_index(drop=True)
    print('subcorpus: vogal %d, frase %d gravações' % (len(IV), len(IP)))

    vall = pd.read_pickle(dp('a2_vowel_all_index.pkl'))
    G_phr = pd.read_pickle(dp('a2_egemaps_phrase.pkl')).reindex(idx[mp].index)
    G_vall = pd.read_pickle(dp('a2_egemaps_vowel_all.pkl')).reindex(vall.index)
    COLS_EG = list(G_phr.columns)
    Xg = {'frase': limpa(G_phr.values),
          'vogal': limpa(pd.DataFrame(G_vall.values, index=vall.speaker_id.values)
                         .groupby(level=0).mean().reindex(idx.speaker_id.values[mv]).values)}
    EMB, EMB1 = {}, {}
    for t in MODELOS:
        a = sorted(glob.glob(dp('emb_%s_vowagg_L4.npy' % t)))
        b = sorted(glob.glob(dp('emb_%s_layers_*_L4.npy' % t)))
        if a and b:
            L = np.load(b[0])
            EMB[t] = {'vogal': np.load(a[0]), 'frase': L[mp]}
            EMB1[t] = L[mv]            # uma gravação de vogal por sessão
        else:
            print('aviso: faltam embeddings de %s' % NOME[t])
    REP = {}
    for tk in ('vogal', 'frase'):
        REP[tk] = {'egemaps': Xg[tk]}
        for t in EMB:
            REP[tk][t] = EMB[t][tk]
        for t in EMB:
            REP[tk][t + '+egemaps'] = np.hstack([EMB[t][tk], Xg[tk]])
    CAND = lambda nome: CAND_EG if nome == 'egemaps' else CAND_EMB
    T = {'vogal': IV, 'frase': IP}
    Y = {k: T[k].label.values.astype(int) for k in T}
    G = {k: T[k].talkerid.values for k in T}
    DEM = {k: np.c_[T[k].talkerage.values.astype(float),
                    (T[k].talkersex == 'm').values.astype(float)] for k in T}
    DAT = {k: T[k].anos.values.astype(float)[:, None] for k in T}
    R = {}            # tabelas para o relatório

    # eGeMAPS só do /a/ em pitch habitual (arquivo <sessão>-a_n.wav)
    cva = col_wav(vall)
    an = vall[[bool(re.search(r'(^|-)a_n(\.|$)', base_wav(w))) for w in vall[cva].values]] \
        if cva else vall.iloc[0:0]
    Gan = pd.DataFrame(G_vall.loc[an.index].values, index=an.speaker_id.values,
                       columns=G_vall.columns).groupby(level=0).mean()
    materiais = {'vogal, bateria média': pd.DataFrame(Xg['vogal'], columns=COLS_EG),
                 'vogal, /a/ habitual': Gan.reindex(IV.speaker_id.values)
                 .reset_index(drop=True),
                 'frase': pd.DataFrame(Xg['frase'], columns=COLS_EG)}
    print('/a/ habitual: %d arquivos, %d de %d sessões cobertas'
          % (len(an), int(materiais['vogal, /a/ habitual'].notna().any(axis=1).sum()), len(IV)))

    # ═════════════════ A. as 235 sessões saudáveis fora ═════════════════════
    secao('A. SESSÕES SAUDÁVEIS FORA DO SUBCORPUS PAREADO')
    try:
        dentro = set(idx.sessionid)
        H = META[META.label == 0].copy()
        H['no_subcorpus'] = H.sessionid.isin(dentro)
        fora = H[~H.no_subcorpus]
        print('saudáveis no banco: %d | no subcorpus: %d | fora: %d'
              % (len(H), int(H.no_subcorpus.sum()), len(fora)))
        # onde estão os áudios
        raizes = set()
        if AUDIO_ARG:
            raizes.add(AUDIO_ARG)
        if 'wav' in idx.columns:
            for w in idx.wav.values[:50]:
                for cand in (str(w), os.path.join(DIR, base_wav(w))):
                    if os.path.exists(cand):
                        raizes.add(os.path.dirname(os.path.abspath(cand)))
        arquivos = {}
        for r in raizes:
            for f in glob.glob(os.path.join(r, '**', '*'), recursive=True):
                b = base_wav(f).lower()
                if b.endswith(('.wav', '.nsp', '.egg')) is False:
                    continue
                arquivos.setdefault(so_digitos(b.split('-')[0]), []).append(b)
        nvall = set(so_digitos(v) for v in vall.speaker_id.values)
        linhas = []
        for _, r in fora.iterrows():
            fs = arquivos.get(int(r.sessionid), [])
            frase = any('phrase' in f or 'satz' in f for f in fs)
            vog = any(re.search(r'-(a|i|u)_', f) for f in fs)
            if not raizes:
                motivo = 'áudios não localizados nesta máquina'
            elif not fs:
                motivo = 'nenhum arquivo da sessão no disco'
            elif not frase and vog:
                motivo = 'sem a frase'
            elif frase and not vog:
                motivo = 'sem as vogais'
            elif not frase and not vog:
                motivo = 'sem frase e sem vogais'
            else:
                motivo = 'tem as duas tarefas (verificar)'
            linhas.append({'sessionid': int(r.sessionid), 'talkerid': r.talkerid,
                           'idade': r.talkerage, 'sexo': r.talkersex, 'ano': r.ano,
                           'na_lista_de_vogais': int(r.sessionid) in nvall,
                           'arquivos': len(fs), 'motivo': motivo})
        A = pd.DataFrame(linhas)
        A.to_csv(sp('B23_A_saudaveis_fora.csv'), index=False)
        resumoA = A.motivo.value_counts().rename_axis('motivo').reset_index(name='sessões')
        comp = pd.DataFrame([
            {'grupo': g_, 'sessões': len(d_), 'idade média': round(d_.talkerage.mean(), 1),
             'DP': round(d_.talkerage.std(), 1), '% mulheres': round(100 * (d_.talkersex == 'w').mean(), 1),
             '% gravadas 1997-98': round(100 * d_.ano.isin([1997, 1998]).mean(), 1)}
            for g_, d_ in (('saudáveis no subcorpus', H[H.no_subcorpus]),
                           ('saudáveis fora', fora))])
        print(resumoA.to_string(index=False)); print(comp.to_string(index=False))
        R['A_motivo'], R['A_comp'] = resumoA, comp
    except Exception as e:
        print('parte A falhou: %r' % e)

    # ═════════════════ B. período de gravação ═══════════════════════════════
    secao('B. PERÍODO DE GRAVAÇÃO COMO CONFUNDIDOR')
    try:
        tab = pd.crosstab(META.ano, META.sessiontype).rename(
            columns={'n': 'saudáveis (banco)', 'p': 'patológicas (banco)'})
        sub = IV.drop_duplicates('sessionid')
        tab2 = pd.crosstab(sub.ano, sub.label).rename(
            columns={0: 'saudáveis (subcorpus)', 1: 'patológicas (subcorpus)'})
        anos = tab.join(tab2, how='outer').fillna(0).astype(int).reset_index()
        anos.to_csv(sp('B23_B_sessoes_por_ano.csv'), index=False)
        print(anos.to_string(index=False))
        R['B_anos'] = anos

        y, g = Y['vogal'], G['vogal']
        base = {}
        for nome, C in (('data', DAT['vogal']), ('idade + sexo', DEM['vogal']),
                        ('idade + sexo + data', np.hstack([DEM['vogal'], DAT['vogal']]))):
            s, a, _ = sonda(None, C, y, g); base[nome] = s
            lo, hi = ic_auc(s, y, g)
            print('  %-22s AUC %.3f %s' % (nome, a, fic(lo, hi)))
        d, lo, hi, p = ic_dif(base['idade + sexo + data'], base['idade + sexo'], y, g)
        hs = META[META.label == 0]
        rho = spearmanr(hs.talkerage, hs.anos, nan_policy='omit')[0]
        Bbase = pd.DataFrame(
            [{'modelo': n, 'AUC': f3(auc(s, y)), 'IC 95%': fic(*ic_auc(s, y, g))}
             for n, s in base.items()] +
            [{'modelo': 'ganho da data sobre idade + sexo', 'AUC': '%+.3f' % d,
              'IC 95%': fic(lo, hi)}])
        print('  ganho da data: %s  p=%.4f' % (fdif(d, lo, hi), p))
        print('  Spearman idade × data entre saudáveis do banco: %.3f' % rho)
        R['B_base'], R['B_rho'] = Bbase, rho
        Bbase.to_csv(sp('B23_B_baselines_data.csv'), index=False)

        # S7 com e sem a data
        linhas = []
        for tk in ('vogal', 'frase'):
            y, g = Y[tk], G[tk]
            ref_as, _, _ = sonda(None, DEM[tk], y, g)
            ref_asd, _, _ = sonda(None, np.hstack([DEM[tk], DAT[tk]]), y, g)
            for nome, X in REP[tk].items():
                s1, a1, _ = sonda(X, DEM[tk], y, g, CAND(nome))
                s2, a2, _ = sonda(X, np.hstack([DEM[tk], DAT[tk]]), y, g, CAND(nome))
                d1 = ic_dif(s1, ref_as, y, g); d2 = ic_dif(s2, ref_asd, y, g)
                linhas.append({'tarefa': TAREFA_EN[tk], 'representação': NOME[nome],
                               'AUC rep+idade+sexo': round(a1, 3),
                               'S7 do artigo': REF_S7.get((tk, nome)),
                               'ganho sobre idade+sexo': fdif(*d1[:3]),
                               'AUC rep+idade+sexo+data': round(a2, 3),
                               'ganho sobre idade+sexo+data': fdif(*d2[:3]),
                               'p': d2[3]})
                print('  %-6s %-24s %.3f (S7 %.3f) | +data %.3f  ganho %s'
                      % (tk, NOME[nome], a1, REF_S7.get((tk, nome), np.nan), a2,
                         fdif(*d2[:3])), flush=True)
        S7d = pd.DataFrame(linhas)
        S7d['sobrevive BH 5%'] = bh(S7d.p.values)
        S7d['p'] = S7d.p.map(lambda v: '< 0.001' if v < 0.001 else '%.3f' % v)
        S7d.to_csv(sp('B23_B_S7_com_data.csv'), index=False)
        R['B_S7'] = S7d
    except Exception as e:
        import traceback; traceback.print_exc(); print('parte B falhou: %r' % e)

    # ═════════════════ C. idade por grupo ═══════════════════════════════════
    secao('C. PREVISÃO DA IDADE POR GRUPO (R² e MAE em anos)')
    try:
        linhas = []
        for tk in ('vogal', 'frase'):
            for nome in ['egemaps'] + list(EMB):
                X = REP[tk][nome]
                for grupo, m in (('todos', np.ones(len(Y[tk]), bool)),
                                 ('saudáveis', Y[tk] == 0), ('patológicos', Y[tk] == 1)):
                    idade = T[tk].talkerage.values.astype(float)[m]
                    r2, mae, mae0, rho = regressao_idade(X[m], idade, G[tk][m])
                    linhas.append({'tarefa': TAREFA_EN[tk], 'representação': NOME[nome],
                                   'grupo': grupo, 'n': int(m.sum()),
                                   'DP da idade': round(idade.std(), 1),
                                   'R²': round(r2, 3), 'MAE (anos)': round(mae, 1),
                                   'MAE prevendo a média': round(mae0, 1),
                                   'Spearman': round(rho, 3)})
                    print('  %-6s %-12s %-12s R² %+.3f  MAE %.1f (média %.1f)'
                          % (tk, NOME[nome], grupo, r2, mae, mae0), flush=True)
        C_ = pd.DataFrame(linhas); C_.to_csv(sp('B23_C_idade_por_grupo.csv'), index=False)
        R['C'] = C_

        # diagnóstico do eGeMAPS na vogal: correlação de parâmetros clássicos
        # com a idade dentro dos saudáveis, por sexo, em três materiais
        lin = []
        for mat, D in materiais.items():
            TT = IV if mat != 'frase' else IP
            for sexo in ('w', 'm'):
                m = ((TT.label == 0) & (TT.talkersex == sexo)).values
                for rot, col in VOZ.items():
                    if col in D.columns:
                        v = D[col].values[m]; ok = np.isfinite(v)
                        if ok.sum() > 10:
                            lin.append({'material': mat, 'sexo': sexo, 'parâmetro': rot,
                                        'n': int(ok.sum()),
                                        'Spearman com idade': round(spearmanr(
                                            TT.talkerage.values[m][ok], v[ok])[0], 3)})
        Cv = pd.DataFrame(lin); Cv.to_csv(sp('B23_C_parametros_vs_idade.csv'), index=False)
        R['C_voz'] = Cv
        # o mesmo regressor sem PCA, para ver se o R² negativo vem do ajuste
        lin = []
        for mat, D in materiais.items():
            TT = IV if mat != 'frase' else IP
            Xd = limpa(D.values)
            r2, mae, mae0, _ = regressao_idade(Xd, TT.talkerage.values.astype(float),
                                               TT.talkerid.values)
            lin.append({'material': mat, 'R² eGeMAPS (todos)': round(r2, 3),
                        'MAE': round(mae, 1), 'MAE prevendo a média': round(mae0, 1)})
        R['C_eg'] = pd.DataFrame(lin)
        print(R['C_eg'].to_string(index=False))
    except Exception as e:
        import traceback; traceback.print_exc(); print('parte C falhou: %r' % e)

    # ═════════════════ D. /a/ em pitch habitual ═════════════════════════════
    secao('D. /a/ EM PITCH HABITUAL')
    try:
        cw = col_wav(IV)
        if cw:
            cond = IV[cw].map(lambda w: re.sub(r'^\d+-', '', base_wav(w)).rsplit('.', 1)[0])
            qual = cond.value_counts().rename_axis('arquivo de vogal no índice') \
                .reset_index(name='sessões')
        else:
            qual = pd.DataFrame({'arquivo de vogal no índice': ['coluna de arquivo ausente'],
                                 'sessões': [len(IV)]})
        print(qual.to_string(index=False)); R['D_qual'] = qual
        cv_ = col_wav(vall)
        if cv_:
            cv_all = vall[cv_].map(lambda w: re.sub(r'^\d+-', '', base_wav(w)).rsplit('.', 1)[0])
            bat = cv_all.value_counts().rename_axis('condição').reset_index(name='arquivos')
            R['D_bateria'] = bat
            print('bateria de vogais (todos os arquivos):'); print(bat.to_string(index=False))
        y, g = Y['vogal'], G['vogal']
        ref, _, _ = sonda(None, DEM['vogal'], y, g)
        lin = []
        Xan = limpa(materiais['vogal, /a/ habitual'].values)
        falt = int(np.isnan(materiais['vogal, /a/ habitual'].values).all(axis=1).sum())
        conjuntos = [('eGeMAPS', Xan, CAND_EG)]
        eh_an = cw and (cond == 'a_n').all()
        if eh_an:
            for t in EMB1:
                conjuntos.append((NOME[t], EMB1[t], CAND_EMB))
        for rot, X, cc in conjuntos:
            s, a, _ = sonda(X, None, y, g, cc)
            s2, a2, _ = sonda(X, DEM['vogal'], y, g, cc)
            lin.append({'representação, /a/ habitual': rot, 'AUC': round(a, 3),
                        'Δ vs idade+sexo': fdif(*ic_dif(s, ref, y, g)[:3]),
                        'AUC com idade+sexo': round(a2, 3),
                        'ganho sobre idade+sexo': fdif(*ic_dif(s2, ref, y, g)[:3])})
            print('  %-14s AUC %.3f | +idade+sexo %.3f' % (rot, a, a2), flush=True)
        D_ = pd.DataFrame(lin); D_.to_csv(sp('B23_D_a_habitual.csv'), index=False)
        R['D'], R['D_nota'] = D_, (falt, bool(eh_an))
        if not eh_an:
            print('  A gravação de vogal do índice não é /a/ habitual em todas as sessões;')
            print('  embeddings de /a/ habitual exigem extração nova (só eGeMAPS rodou).')
    except Exception as e:
        import traceback; traceback.print_exc(); print('parte D falhou: %r' % e)

    # ═════════════════ E. duração e taxa de fala ════════════════════════════
    secao('E. DURAÇÃO DA FRASE E TAXA DE FALA')
    try:
        dur = None
        for c in IP.columns:
            if re.search(r'dur|seconds|segundos|len_s', str(c), re.I) and \
                    pd.api.types.is_numeric_dtype(IP[c]):
                dur, fonte = IP[c].values.astype(float), 'coluna %s do índice' % c
                break
        if dur is None and col_wav(IP):
            try:
                import soundfile as sf
                vals = []
                for w in IP[col_wav(IP)].values:
                    v = np.nan
                    for cand in [str(w), os.path.join(DIR, base_wav(w))] + \
                            ([os.path.join(AUDIO_ARG, base_wav(w))] if AUDIO_ARG else []):
                        if os.path.exists(cand):
                            v = sf.info(cand).duration; break
                    vals.append(v)
                vals = np.array(vals)
                if np.isfinite(vals).mean() > 0.9:
                    dur, fonte = limpa(vals[:, None])[:, 0], 'cabeçalho dos wav'
            except ImportError:
                pass
        rit = [c for c in RITMO if c in COLS_EG]
        y, g = Y['frase'], G['frase']
        ref, _, _ = sonda(None, DEM['frase'], y, g)
        lin = []
        if dur is not None:
            s, a, _ = sonda(None, dur[:, None], y, g)
            lin.append({'modelo': 'duração (%s)' % fonte, 'AUC': f3(a),
                        'IC 95%': fic(*ic_auc(s, y, g))})
            sd, ad, _ = sonda(None, np.c_[DEM['frase'], dur], y, g)
            lin.append({'modelo': 'idade + sexo + duração', 'AUC': f3(ad),
                        'IC 95%': fdif(*ic_dif(sd, ref, y, g)[:3]) + ' sobre idade+sexo'})
        Xr = limpa(G_phr[rit].values) if rit else None
        if Xr is not None:
            s, a, _ = sonda(None, Xr, y, g)
            lin.append({'modelo': 'ritmo eGeMAPS (%d descritores)' % len(rit), 'AUC': f3(a),
                        'IC 95%': fic(*ic_auc(s, y, g))})
            sr, ar, _ = sonda(None, np.c_[DEM['frase'], Xr], y, g)
            lin.append({'modelo': 'idade + sexo + ritmo', 'AUC': f3(ar),
                        'IC 95%': fdif(*ic_dif(sr, ref, y, g)[:3]) + ' sobre idade+sexo'})
        E1 = pd.DataFrame(lin); print(E1.to_string(index=False)); R['E_auc'] = E1
        # correlação com idade em cada grupo
        lin = []
        variaveis = ([('duração', dur)] if dur is not None else []) + \
            [(c, G_phr[c].values) for c in rit]
        for rot, v in variaveis:
            for grupo, m in (('saudáveis', y == 0), ('patológicos', y == 1)):
                ok = m & np.isfinite(v)
                lin.append({'variável': rot, 'grupo': grupo,
                            'média': round(float(np.nanmean(v[ok])), 3),
                            'Spearman com idade': round(spearmanr(
                                IP.talkerage.values[ok], v[ok])[0], 3)})
        E2 = pd.DataFrame(lin); R['E_rho'] = E2
        # controle: duração (ou ritmo) entra dos dois lados do contraste
        ctrl = dur[:, None] if dur is not None else Xr
        lin = []
        if ctrl is not None:
            se, ae, _ = sonda(Xg['frase'], ctrl, y, g, CAND_EG)
            for t in EMB:
                s, a, _ = sonda(EMB[t]['frase'], ctrl, y, g, CAND_EMB)
                lin.append({'contraste com %s como covariável' %
                            ('duração' if dur is not None else 'ritmo'):
                            '%s − eGeMAPS' % NOME[t],
                            'AUC embedding': round(a, 3), 'AUC eGeMAPS': round(ae, 3),
                            'diferença': fdif(*ic_dif(s, se, y, g)[:3])})
        E3 = pd.DataFrame(lin); R['E_ctrl'] = E3
        print(E3.to_string(index=False))
        for n_, D_ in (('B23_E_auc.csv', E1), ('B23_E_idade.csv', E2), ('B23_E_controle.csv', E3)):
            D_.to_csv(sp(n_), index=False)
    except Exception as e:
        import traceback; traceback.print_exc(); print('parte E falhou: %r' % e)

    relatorio(R, sp('relatorio_bloco23.html'), DIR)
    print('\n' + '=' * 68)
    print('relatório: %s' % sp('relatorio_bloco23.html'))
    print('tempo    : %.1f min' % ((time.time() - t0) / 60))
    print('✅ Bloco 23 completo')


def col_wav(df):
    for c in ('wav', 'path', 'file', 'arquivo', 'filename'):
        if c in df.columns:
            return c
    for c in df.columns:
        if df[c].dtype == object and df[c].astype(str).str.contains(
                r'\.(wav|nsp)$', case=False, regex=True).mean() > 0.5:
            return c
    return None


# ──────────────────────────── relatório HTML ────────────────────────────────
CSS = """
body{background:#000;color:#fff;font:14px/1.6 'Segoe UI',Roboto,Arial,sans-serif;
margin:0;padding:34px 28px;}
h1{font-size:22px;margin:0 0 4px;color:#fff;}
h2{font-size:16px;margin:32px 0 10px;border-bottom:1px solid #fff;padding-bottom:6px;color:#fff;}
.sub{color:#bbb;font-size:12px;margin-bottom:22px;}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:13px;}
th{background:#fff;color:#000;text-align:left;padding:7px 9px;font-weight:700;}
td{padding:6px 9px;border-bottom:1px solid #444;color:#fff;font-variant-numeric:tabular-nums;}
tr:nth-child(even) td{background:#111;}
.nota{color:#ccc;font-size:12.5px;margin:8px 0 0;}
.cx{border:1px solid #fff;padding:12px 15px;margin:14px 0;}
"""


def relatorio(R, caminho, DIR):
    esc = lambda s: _html.escape(str(s))

    def tab(k):
        d = R.get(k)
        if d is None or not len(d):
            return '<p class="nota">(não calculado nesta rodada)</p>'
        h = '<tr>' + ''.join('<th>%s</th>' % esc(c) for c in d.columns) + '</tr>'
        b = ''.join('<tr>' + ''.join('<td>%s</td>' % esc(v) for v in r) + '</tr>'
                    for r in d.values)
        return '<table>%s%s</table>' % (h, b)

    rho = R.get('B_rho')
    nD = R.get('D_nota', (0, False))
    H = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">',
         '<title>Bloco 23</title><style>%s</style></head><body>' % CSS,
         '<h1>Bloco 23 · experimentos do Revisor 1</h1>',
         '<div class="sub">%s · %s</div>' % (time.strftime('%d/%m/%Y %H:%M'), esc(DIR)),
         '<h2>A. Sessões saudáveis fora do subcorpus pareado</h2>', tab('A_motivo'),
         tab('A_comp'),
         '<p class="nota">Lista sessão a sessão em B23_A_saudaveis_fora.csv.</p>',
         '<h2>B. Período de gravação</h2>', tab('B_anos'), tab('B_base'),
         '<p class="nota">Correlação de Spearman entre idade e data entre os saudáveis '
         'do banco: %s.</p>' % ('n/d' if rho is None else '%.3f' % rho),
         '<h3>Tabela S7 refeita com a data entre as covariáveis</h3>', tab('B_S7'),
         '<div class="cx">A coluna "S7 do artigo" serve para conferir a reprodução. '
         'A pergunta do revisor é respondida pela última coluna de ganho: o que a '
         'representação acrescenta depois de idade, sexo e período de gravação.</div>',
         '<h2>C. Idade prevista dentro de cada grupo</h2>', tab('C'),
         '<h3>Parâmetros clássicos × idade, só saudáveis</h3>', tab('C_voz'),
         '<h3>eGeMAPS sem PCA, por material</h3>', tab('C_eg'),
         '<h2>D. /a/ em pitch habitual</h2>', tab('D_qual'), tab('D_bateria'), tab('D'),
         '<p class="nota">Sessões sem /a/ habitual imputadas pela mediana: %d. '
         'Embeddings de /a/ habitual %s.</p>'
         % (nD[0], 'incluídos' if nD[1] else 'exigem extração nova'),
         '<h2>E. Duração da frase e taxa de fala</h2>', tab('E_auc'), tab('E_rho'),
         tab('E_ctrl'),
         '</body></html>']
    open(caminho, 'w', encoding='utf-8').write('\n'.join(H))


if __name__ == '__main__':
    main()
