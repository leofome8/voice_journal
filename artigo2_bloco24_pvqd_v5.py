#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ═══════════════════════════════════════════════════════════════
#  BLOCO 24 — segunda base: Perceptual Voice Qualities Database (PVQD)
#
#  Pedido do Revisor 1: testar o baseline demográfico fora da SVD, numa
#  base com notas perceptivas de severidade. O PVQD (Walden, Mendeley
#  Data, doi 10.17632/9dz247gnyb, CC BY 4.0) tem 296 gravações com /a/,
#  /i/ e as frases do CAPE-V, idade, sexo, indicação de disfonia em
#  parte dos arquivos e notas CAPE-V e GRBAS.
#
#  O que este bloco mede, com o mesmo protocolo do artigo:
#   1. Composição: idade e sexo por grupo (disfonia sim/não) e
#      correlação da idade com a severidade CAPE-V.
#   2. Baseline demográfico: idade, sexo e idade+sexo prevendo
#      (a) o rótulo de disfonia, quando houver as duas classes, e
#      (b) a severidade global CAPE-V (contínua).
#   3. Representações acústicas (eGeMAPS e camada 4 de wav2vec 2.0,
#      HuBERT e WavLM, congeladas, média sobre os quadros, janela de
#      6 s, iguais às da SVD) em três materiais: /a/ sustentado, fala
#      encadeada e arquivo inteiro. Para cada uma: contra o baseline
#      e somada a ele.
#   4. Idade prevista só no grupo sem disfonia (MAE em anos).
#
#  O PVQD guarda vogais e frases no MESMO arquivo. O bloco separa por
#  energia: o primeiro trecho contínuo longo é o /a/, o que vem depois
#  dos trechos longos iniciais é a fala encadeada. As fronteiras ficam
#  em B24_segmentos.csv para conferência; o arquivo inteiro roda sempre
#  como terceira condição, sem depender da segmentação.
#
#  Instalação (uma vez, no Anaconda Prompt):
#      conda activate svd
#      pip install opensmile transformers soundfile openpyxl
#      (torch já deve estar no ambiente dos blocos de extração)
#
#  Uso:
#      python artigo2_bloco24_pvqd.py C:\caminho\da\pasta\do\PVQD
#  A pasta é a que sai ao descompactar o download do Mendeley; o
#  script procura os .wav e as planilhas .xlsx dentro dela, em
#  qualquer subpasta. Extração de atributos fica em cache
#  (B24_cache.npz): a segunda rodada vai direto às análises.
# ═══════════════════════════════════════════════════════════════
import os, sys, re, glob, time, html as _html
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV

SR, JANELA, CAMADA = 16000, 6.0, 4
SEEDS, FOLDS, B_BOOT = [42, 7, 101, 2024, 31337], 5, 2000
MODELOS = {'wav2vec 2.0': 'facebook/wav2vec2-base',
           'HuBERT': 'facebook/hubert-base-ls960',
           'WavLM': 'microsoft/wavlm-base-plus'}
CAND = {'eGeMAPS': [10, 25, 50, 88]}
CAND_EMB = [10, 25, 50, 100]
ALPHAS = np.logspace(-2, 4, 13)
CALIPER = 3     # anos, no pareamento por idade
MATERIAIS = ['/a/ sustentado', 'fala encadeada', 'arquivo inteiro']

if os.environ.get('B24_RAPIDO'):
    SEEDS, B_BOOT = SEEDS[:2], 100


# ─────────────────────────── leitura das planilhas ──────────────────────────
def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def chave_arquivo(v):
    b = os.path.basename(str(v).replace('\\', '/'))
    return norm(re.sub(r'\.(wav|WAV)$', '', b))


def acha_col(df, padroes, evitar=()):
    for p in padroes:
        for c in df.columns:
            n = norm(c)
            if re.search(p, n) and not any(re.search(e, n) for e in evitar):
                return c
    return None


def le_planilhas(pasta):
    """Lê todas as abas de todos os .xlsx/.csv e devolve uma tabela por
    arquivo de áudio: idade, sexo, disfonia (se houver) e severidade CAPE-V."""
    abas = []
    for p in glob.glob(os.path.join(pasta, '**', '*.*'), recursive=True):
        if p.lower().endswith(('.xlsx', '.xls')):
            try:
                for nome, df in pd.read_excel(p, sheet_name=None).items():
                    abas.append((os.path.basename(p), nome, df))
            except Exception as e:
                print('  não li %s: %r' % (p, e))
        elif p.lower().endswith('.csv'):
            try:
                abas.append((os.path.basename(p), '', pd.read_csv(p)))
            except Exception:
                pass
    print('planilhas encontradas:')
    for arq, aba, df in abas:
        print('  %-40s %-18s %4d linhas | %s' % (arq[:40], aba[:18], len(df),
                                                ', '.join(map(str, df.columns[:8]))))

    def com_cabecalho(df):
        # algumas abas têm o cabeçalho na 2ª ou 3ª linha
        if acha_col(df, [r'^file', r'filename', r'^name', r'participant', r'^id$']) is not None:
            return df
        for i in range(min(6, len(df))):
            linha = [norm(x) for x in df.iloc[i].values]
            if any(re.search(r'^file|filename|^name|participant', x) for x in linha):
                novo = df.iloc[i + 1:].copy(); novo.columns = df.iloc[i].values
                return novo
        return df

    dem, sev, sev_fonte = None, None, None
    for arq, aba, df in abas:
        df = com_cabecalho(df.dropna(how='all'))
        cf = acha_col(df, [r'^file', r'filename', r'^name', r'participant', r'^id$'])
        if cf is None:
            continue
        ca = acha_col(df, [r'^age', r'idade', r'age'])
        cs = acha_col(df, [r'^sex', r'gender', r'^sexo'])
        if dem is None and ca is not None and cs is not None:
            cd = acha_col(df, [r'diagnos', r'dysphon', r'complaint', r'patient', r'disorder'],
                          evitar=[r'age', r'sex'])
            dem = pd.DataFrame({'chave': df[cf].map(chave_arquivo),
                                'idade': pd.to_numeric(df[ca], errors='coerce'),
                                'sexo': df[cs].astype(str).str.strip().str.upper().str[0],
                                'disfonia_txt': df[cd].astype(str) if cd else np.nan})
            print('\ndemografia: %s / %s  (arquivo=%s, idade=%s, sexo=%s, disfonia=%s)'
                  % (arq, aba, cf, ca, cs, cd))
        # severidade CAPE-V. Formato do PVQD: aba CAPE-V em formato longo, com
        # 'Characteristics' (Severity, Roughness...) e 'Average all ratings all times';
        # ou cape_v_severity_only.xlsx, com uma coluna por avaliador e sessão.
        eh_capev = 'cape' in norm(aba) or 'cape' in norm(arq)
        if eh_capev:
            cc = acha_col(df, [r'characteristic', r'dimension', r'parameter'])
            cm = acha_col(df, [r'averageall', r'average', r'mean'])
            crat = [c for c in df.columns if re.search(r'rater', norm(c))]
            sel = df
            if cc is not None:
                sel = df[df[cc].astype(str).str.lower().str.contains('sever')]
            elif 'sever' not in norm(arq) + norm(aba):
                sel = None
            if sel is not None and len(sel) > 100:
                if cm is not None:
                    num, fonte = pd.to_numeric(sel[cm], errors='coerce'), cm
                elif crat:
                    num = sel[crat].apply(pd.to_numeric, errors='coerce').mean(axis=1)
                    fonte = 'média de %d colunas de avaliador' % len(crat)
                else:
                    num = None
                if num is not None and num.notna().sum() > 100 and \
                        (sev is None or (cm is not None and sev_fonte != 'media')):
                    s_ = pd.DataFrame({'chave': sel[cf].map(chave_arquivo), 'severidade': num})
                    s_ = s_.dropna().groupby('chave', as_index=False).severidade.mean()
                    if sev is None or cm is not None:
                        sev, sev_fonte = s_, ('media' if cm is not None else 'raters')
                        print('severidade CAPE-V: %s / %s  (%s, %d arquivos)'
                              % (arq, aba, fonte, len(sev)))
    if dem is None:
        print('\nPARE. Não achei uma aba com arquivo, idade e sexo. Mande este log.')
        sys.exit(1)
    dem = dem.dropna(subset=['idade']).drop_duplicates('chave')
    t = dem.disfonia_txt.astype(str).str.strip().str.lower()
    # PVQD: 'N' = sem disfonia; 'Y' ou um diagnóstico escrito (MTD, paralisia,
    # lesões, atrofia...) = com disfonia; vazio = sem rótulo
    vazio = t.isin(['', 'nan', 'none', 'n/a', 'na', '?', '-'])
    neg = t.str.match(r'^(n|no|não|nao|0|false|normal|healthy|wnl)$')
    dem['disfonia'] = np.where(vazio, np.nan, np.where(neg, 0, 1))
    print('  exemplos de ID na demografia: %s' % list(dem.chave[:5]))
    vc = dem.disfonia_txt.astype(str).str.strip().value_counts().head(12)
    print('  valores da coluna de diagnóstico: %s' % {k: int(v) for k, v in vc.items()})
    if sev is None:
        print('aviso: não achei a severidade CAPE-V; as análises de severidade ficam de fora.')
    return dem, sev


def casa_chaves(chaves, alvo):
    """Liga cada chave de planilha a uma chave de áudio: igual, ou uma é
    prefixo da outra (ex.: 'bl01' na demografia e 'bl01enss' no wav).
    Só aceita quando a ligação é única."""
    alvo = list(alvo); mapa = {}
    for k in chaves:
        if not k or k == 'nan':
            continue
        if k in alvo:
            mapa[k] = k; continue
        c = [a for a in alvo if a.startswith(k) or k.startswith(a)]
        if len(c) == 1:
            mapa[k] = c[0]
        elif len(c) > 1:
            # prefere a que começa com a chave seguida de letra (bl01 → bl01enss, não bl010...)
            c2 = [a for a in c if a.startswith(k) and not a[len(k):len(k) + 1].isdigit()]
            if len(c2) == 1:
                mapa[k] = c2[0]
    return mapa


# ─────────────────────────── áudio e segmentação ────────────────────────────
def carrega(p):
    import soundfile as sf
    x, sr = sf.read(p, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype('float32')
    return x


def segmenta(x):
    """Trechos de energia acima de −35 dB do máximo, quadros de 25 ms,
    juntando lacunas < 150 ms. Vogal = primeiro trecho contínuo ≥ 1 s;
    fala encadeada = tudo depois do último trecho longo do bloco inicial."""
    q = int(0.025 * SR)
    n = len(x) // q
    if n < 10:
        return None, None, []
    e = 10 * np.log10(np.mean(x[:n * q].reshape(n, q) ** 2, axis=1) + 1e-12)
    ativo = e > e.max() - 35
    seg, ini = [], None
    for i, a in enumerate(np.r_[ativo, False]):
        if a and ini is None:
            ini = i
        elif not a and ini is not None:
            seg.append([ini, i]); ini = None
    junt = []
    for s in seg:
        if junt and s[0] - junt[-1][1] < 6:
            junt[-1][1] = s[1]
        else:
            junt.append(s)
    seg = [(a * q, b * q) for a, b in junt if (b - a) * q >= 0.25 * SR]
    longos = [i for i, (a, b) in enumerate(seg) if b - a >= 1.0 * SR]
    if not longos:
        return None, None, seg
    vog = seg[longos[0]]
    # bloco inicial de vogais: longos consecutivos a partir do primeiro
    ult = longos[0]
    for i in longos[1:]:
        if i == ult + 1:
            ult = i
        else:
            break
    resto = seg[ult + 1:]
    fala = (resto[0][0], resto[-1][1]) if resto else None
    return vog, fala, seg


# ─────────────────────────── extração de atributos ──────────────────────────
def extrai(arquivos, cache):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z['chaves']) == [chave_arquivo(a) for a in arquivos]:
            print('atributos lidos do cache %s' % cache)
            return {k: z[k] for k in z.files}
    import opensmile, torch
    from transformers import AutoFeatureExtractor, AutoModel
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    sinais, segs = {m: [] for m in MATERIAIS}, []
    for p in arquivos:
        x = carrega(p)
        v, f, todos = segmenta(x)
        sinais['/a/ sustentado'].append(x[v[0]:v[1]] if v else None)
        sinais['fala encadeada'].append(x[f[0]:f[1]] if f else None)
        sinais['arquivo inteiro'].append(x)
        segs.append({'arquivo': os.path.basename(p), 'duração total (s)': len(x) / SR,
                     'trechos': len(todos),
                     'vogal início (s)': v[0] / SR if v else np.nan,
                     'vogal fim (s)': v[1] / SR if v else np.nan,
                     'fala início (s)': f[0] / SR if f else np.nan,
                     'fala fim (s)': f[1] / SR if f else np.nan})
    out = {'chaves': np.array([chave_arquivo(a) for a in arquivos]),
           'segmentos': np.array(pd.DataFrame(segs).to_dict('records'), dtype=object)}
    nome_eg = None
    for m in MATERIAIS:
        L = []
        for s in sinais[m]:
            if s is None or len(s) < 0.3 * SR:
                L.append(None); continue
            d = smile.process_signal(s, SR); nome_eg = list(d.columns); L.append(d.values[0])
        dim = len(nome_eg)
        out['eGeMAPS|' + m] = np.array([l if l is not None else np.full(dim, np.nan) for l in L])
    out['nomes_egemaps'] = np.array(nome_eg)
    for rot, hf in MODELOS.items():
        print('extraindo %s (%s)...' % (rot, dev), flush=True)
        fe = AutoFeatureExtractor.from_pretrained(hf)
        mod = AutoModel.from_pretrained(hf, output_hidden_states=True).to(dev).eval()
        for m in MATERIAIS:
            L = []
            for s in sinais[m]:
                if s is None or len(s) < 0.3 * SR:
                    L.append(None); continue
                s = s[:int(JANELA * SR)]
                ent = fe(s, sampling_rate=SR, return_tensors='pt').input_values.to(dev)
                with torch.no_grad():
                    h = mod(ent).hidden_states[CAMADA][0]
                L.append(h.mean(0).cpu().numpy())
            dim = next(l for l in L if l is not None).shape[0]
            out[rot + '|' + m] = np.array([l if l is not None else np.full(dim, np.nan) for l in L])
        del mod
    np.savez(cache, **out)
    return out


# ───────────────────────────── estatística ──────────────────────────────────
def auc(s, y):
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    r = rankdata(np.concatenate([s[ip], s[ineg]]))
    return (r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2) / (len(ip) * len(ineg))


def limpa(X):
    X = np.asarray(X, float)
    with np.errstate(all='ignore'):
        med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isfinite(X), X, med)


def _transf(X, C, tr, te, k):
    A, B = [], []
    if X is not None:
        sx = StandardScaler().fit(X[tr])
        pc = PCA(n_components=int(min(k, X.shape[1], len(tr) - 1)), random_state=0) \
            .fit(sx.transform(X[tr]))
        A.append(pc.transform(sx.transform(X[tr]))); B.append(pc.transform(sx.transform(X[te])))
    if C is not None:
        sc = StandardScaler().fit(C[tr]); A.append(sc.transform(C[tr])); B.append(sc.transform(C[te]))
    return np.hstack(A), np.hstack(B)


def oof(X, C, y, tipo, cands):
    """tipo 'cls' → AUC (posto médio entre sementes); 'reg' → previsão média.
    Componentes do PCA escolhidos em CV interna dentro de cada dobra."""
    cands = cands if X is not None else [0]
    saidas = []
    for seed in SEEDS:
        cv = (StratifiedKFold if tipo == 'cls' else KFold)(FOLDS, shuffle=True, random_state=seed)
        o = np.zeros(len(y))
        for tr, te in cv.split(np.zeros(len(y)), y if tipo == 'cls' else None):
            k = cands[0]
            if len(cands) > 1:
                cvi = (StratifiedKFold if tipo == 'cls' else KFold)(5, shuffle=True, random_state=seed)
                nota = {}
                for kk in cands:
                    v = []
                    for a, b in cvi.split(np.zeros(len(tr)), y[tr] if tipo == 'cls' else None):
                        A, B = _transf(X, C, tr[a], tr[b], kk)
                        if tipo == 'cls':
                            m = LogisticRegression(max_iter=3000, class_weight='balanced').fit(A, y[tr[a]])
                            v.append(auc(m.predict_proba(B)[:, 1], y[tr[b]]))
                        else:
                            m = RidgeCV(alphas=ALPHAS).fit(A, y[tr[a]])
                            v.append(-np.mean((m.predict(B) - y[tr[b]]) ** 2))
                    nota[kk] = np.mean(v)
                k = max(cands, key=lambda c: (nota[c], -c))
            A, B = _transf(X, C, tr, te, k)
            if tipo == 'cls':
                o[te] = LogisticRegression(max_iter=3000, class_weight='balanced').fit(A, y[tr]) \
                    .predict_proba(B)[:, 1]
            else:
                o[te] = RidgeCV(alphas=ALPHAS).fit(A, y[tr]).predict(B)
        saidas.append(rankdata(o) / len(o) if tipo == 'cls' else o)
    return np.mean(saidas, axis=0)


def met(s, y, tipo):
    if tipo == 'cls':
        return auc(s, y)
    return spearmanr(s, y)[0]


def boot_dif(sa, sb, y, tipo, seed=0):
    rng = np.random.default_rng(seed); n = len(y); d = []
    for _ in range(B_BOOT):
        ii = rng.integers(0, n, n)
        if tipo == 'cls' and len(np.unique(y[ii])) < 2:
            continue
        d.append(met(sa[ii], y[ii], tipo) - met(sb[ii], y[ii], tipo))
    d = np.array(d)
    return met(sa, y, tipo) - met(sb, y, tipo), np.percentile(d, 2.5), np.percentile(d, 97.5)


def boot_ic(s, y, tipo, seed=0):
    rng = np.random.default_rng(seed); n = len(y); v = []
    for _ in range(B_BOOT):
        ii = rng.integers(0, n, n)
        if tipo == 'cls' and len(np.unique(y[ii])) < 2:
            continue
        v.append(met(s[ii], y[ii], tipo))
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def fd(t):
    return '%+.3f [%+.3f, %+.3f]' % t


# ═══════════════════════════════ principal ══════════════════════════════════
def main():
    t0 = time.time()
    pasta = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    print('=' * 68 + '\nBLOCO 24 — PVQD como segunda base · versão 5 (N = sem disfonia; Y ou diagnóstico = com disfonia)\n' + '=' * 68)
    print('pasta: %s' % pasta)
    dem, sev = le_planilhas(pasta)
    wavs = {}
    for p in glob.glob(os.path.join(pasta, '**', '*.wav'), recursive=True) + \
            glob.glob(os.path.join(pasta, '**', '*.WAV'), recursive=True):
        wavs.setdefault(chave_arquivo(p), p)
    print('  exemplos de áudio: %s' % list(wavs)[:5])
    m1 = casa_chaves(dem.chave.unique(), wavs)
    dem['chave'] = dem.chave.map(m1)
    dem = dem.dropna(subset=['chave']).drop_duplicates('chave')
    if sev is not None:
        m2 = casa_chaves(sev.chave.unique(), wavs)
        sev = sev.assign(chave=sev.chave.map(m2)).dropna(subset=['chave']) \
            .groupby('chave', as_index=False).severidade.mean()
        dem = dem.merge(sev, on='chave', how='left')
    else:
        dem['severidade'] = np.nan
    dem = dem.reset_index(drop=True)
    print('\náudios: %d | com idade e sexo: %d | com severidade: %d | com rótulo de disfonia: %d'
          % (len(wavs), len(dem), int(dem.severidade.notna().sum()), int(dem.disfonia.notna().sum())))
    if len(dem) < 50:
        print('PARE. Poucos áudios casaram com a planilha. Exemplos de chave: planilha %s | wav %s'
              % (list(dem.chave[:3]), list(wavs)[:3]))
        sys.exit(1)
    SAIDA = os.path.join(pasta, 'artigo2_saida'); os.makedirs(SAIDA, exist_ok=True)
    sp = lambda n: os.path.join(SAIDA, n)
    F = extrai([wavs[k] for k in dem.chave], sp('B24_cache.npz'))
    SEG = pd.DataFrame(list(F['segmentos'])); SEG.to_csv(sp('B24_segmentos.csv'), index=False)
    print('segmentação: /a/ achado em %d de %d arquivos; fala encadeada em %d'
          % (SEG['vogal início (s)'].notna().sum(), len(SEG), SEG['fala início (s)'].notna().sum()))
    R = {}

    idade = dem.idade.values.astype(float)
    sexo = (dem.sexo == 'M').values.astype(float)
    DEMO = np.c_[idade, sexo]

    # 1. composição
    lin = []
    for rot, m in (('com disfonia', dem.disfonia == 1), ('sem disfonia', dem.disfonia == 0),
                   ('sem rótulo', dem.disfonia.isna()), ('todos', np.ones(len(dem), bool))):
        d = dem[m]
        if len(d):
            lin.append({'grupo': rot, 'n': len(d), 'idade média': round(d.idade.mean(), 1),
                        'DP': round(d.idade.std(), 1), 'mín–máx': '%d–%d' % (d.idade.min(), d.idade.max()),
                        '% homens': round(100 * (d.sexo == 'M').mean(), 1),
                        'severidade CAPE-V média': round(d.severidade.mean(), 1)})
    R['comp'] = pd.DataFrame(lin)
    ok = dem.severidade.notna().values
    rho_sev = spearmanr(idade[ok], dem.severidade.values[ok])[0] if ok.sum() > 20 else np.nan
    R['rho'] = rho_sev
    print(R['comp'].to_string(index=False)); print('Spearman idade × severidade: %.3f' % rho_sev)

    # desfechos disponíveis
    alvos = []
    yl = dem.disfonia.values
    mk = ~np.isnan(yl)
    if mk.sum() >= 40 and min((yl[mk] == 1).sum(), (yl[mk] == 0).sum()) >= 15:
        alvos.append(('disfonia (sim/não)', 'cls', mk, yl[mk].astype(int)))
    if ok.sum() >= 50:
        alvos.append(('severidade CAPE-V', 'reg', ok, dem.severidade.values[ok]))

    # 2–3. baseline demográfico e acústica
    linhas, ESC = [], {}
    for nome_alvo, tipo, m, y in alvos:
        print('\n── %s (n=%d) ──' % (nome_alvo, m.sum()), flush=True)
        rotulo_met = 'AUC' if tipo == 'cls' else 'Spearman (previsto × observado)'
        base = {}
        for rot, C in (('idade', idade[m, None]), ('sexo', sexo[m, None]), ('idade + sexo', DEMO[m])):
            s = oof(None, C, y, tipo, None); base[rot] = s
            lo, hi = boot_ic(s, y, tipo)
            linhas.append({'desfecho': nome_alvo, 'métrica': rotulo_met, 'material': 'n/a',
                           'modelo': rot, 'valor': round(met(s, y, tipo), 3),
                           'IC 95%': '[%.3f, %.3f]' % (lo, hi), 'Δ vs idade+sexo': '',
                           'ganho sobre idade+sexo': ''})
            print('  %-14s %.3f [%.3f, %.3f]' % (rot, met(s, y, tipo), lo, hi), flush=True)
        ref = base['idade + sexo']
        for mat in MATERIAIS:
            for rep in ['eGeMAPS'] + list(MODELOS):
                X = F[rep + '|' + mat][m]
                if np.isnan(X).all(axis=1).mean() > 0.3:
                    continue
                X = limpa(X)
                cc = CAND.get(rep, CAND_EMB)
                s1 = oof(X, None, y, tipo, cc)
                ESC[(nome_alvo, mat, rep)] = s1
                s2 = oof(X, DEMO[m], y, tipo, cc)
                lo, hi = boot_ic(s1, y, tipo)
                linhas.append({'desfecho': nome_alvo, 'métrica': rotulo_met, 'material': mat,
                               'modelo': rep, 'valor': round(met(s1, y, tipo), 3),
                               'IC 95%': '[%.3f, %.3f]' % (lo, hi),
                               'Δ vs idade+sexo': fd(boot_dif(s1, ref, y, tipo)),
                               'ganho sobre idade+sexo': fd(boot_dif(s2, ref, y, tipo))})
                print('  %-16s %-12s %.3f | +demo %.3f' % (mat, rep, met(s1, y, tipo),
                                                         met(s2, y, tipo)), flush=True)
    R['tab'] = pd.DataFrame(linhas); R['tab'].to_csv(sp('B24_baseline_e_acustica.csv'), index=False)


    # 5. contraste embedding − eGeMAPS (como a Tabela 6 do artigo)
    lin = []
    for nome_alvo, tipo, m, y in alvos:
        for mat in MATERIAIS:
            se = ESC.get((nome_alvo, mat, 'eGeMAPS'))
            if se is None:
                continue
            for rep in MODELOS:
                s = ESC.get((nome_alvo, mat, rep))
                if s is not None:
                    lin.append({'desfecho': nome_alvo, 'material': mat,
                                'contraste': '%s − eGeMAPS' % rep,
                                'diferença [IC 95%]': fd(boot_dif(s, se, y, tipo))})
    R['contr'] = pd.DataFrame(lin); R['contr'].to_csv(sp('B24_contraste_emb_egemaps.csv'), index=False)
    print(R['contr'].to_string(index=False))

    # 6. amostra pareada por sexo e idade (±%d anos), sem reposição
    lin, lin_p = [], []
    if any(a[0].startswith('disfonia') for a in alvos):
        _, _, m, y = [a for a in alvos if a[0].startswith('disfonia')][0]
        ii = np.where(m)[0]
        cas = [i for i in ii if dem.disfonia.values[i] == 1]
        con = [i for i in ii if dem.disfonia.values[i] == 0]
        rng = np.random.default_rng(0); rng.shuffle(cas)
        livres, pares = set(con), []
        for i in cas:
            cand = [j for j in livres if dem.sexo.values[j] == dem.sexo.values[i]
                    and abs(idade[j] - idade[i]) <= CALIPER]
            if cand:
                j = min(cand, key=lambda j: abs(idade[j] - idade[i]))
                livres.discard(j); pares.append((i, j))
        sel = np.array([k for p_ in pares for k in p_])
        if len(pares) >= 20:
            yp = dem.disfonia.values[sel].astype(int)
            lin_p.append({'pares': len(pares),
                          'idade média com disfonia': round(idade[[a for a, b in pares]].mean(), 1),
                          'idade média sem disfonia': round(idade[[b for a, b in pares]].mean(), 1),
                          '% homens': round(100 * sexo[sel].mean(), 1)})
            sb = oof(None, DEMO[sel], yp, 'cls', None)
            lo, hi = boot_ic(sb, yp, 'cls')
            lin.append({'material': 'n/a', 'modelo': 'idade + sexo (controle do pareamento)',
                        'AUC': round(auc(sb, yp), 3), 'IC 95%': '[%.3f, %.3f]' % (lo, hi),
                        'AUC − 0,5': '', 'contraste com eGeMAPS': ''})
            PS = {}
            for mat in MATERIAIS:
                for rep in ['eGeMAPS'] + list(MODELOS):
                    X = F[rep + '|' + mat][sel]
                    if np.isnan(X).all(axis=1).mean() > 0.3:
                        continue
                    s = oof(limpa(X), None, yp, 'cls', CAND.get(rep, CAND_EMB))
                    PS[(mat, rep)] = s
                    lo, hi = boot_ic(s, yp, 'cls')
                    ct = ''
                    if rep != 'eGeMAPS' and (mat, 'eGeMAPS') in PS:
                        ct = fd(boot_dif(s, PS[(mat, 'eGeMAPS')], yp, 'cls'))
                    a = auc(s, yp)
                    lin.append({'material': mat, 'modelo': rep, 'AUC': round(a, 3),
                                'IC 95%': '[%.3f, %.3f]' % (lo, hi),
                                'AUC − 0,5': '%+.3f [%+.3f, %+.3f]' % (a - .5, lo - .5, hi - .5),
                                'contraste com eGeMAPS': ct})
                    print('  pareado %-16s %-12s %.3f' % (mat, rep, a), flush=True)
    R['par_info'], R['par'] = pd.DataFrame(lin_p), pd.DataFrame(lin)
    R['par'].to_csv(sp('B24_pareado_idade_sexo.csv'), index=False)

    # 4. idade no grupo sem disfonia (ou com severidade baixa, se não houver rótulo)
    if (dem.disfonia == 0).sum() >= 30:
        mh, rot_h = (dem.disfonia == 0).values, 'sem disfonia'
    else:
        mh = ok & (dem.severidade.values <= np.nanpercentile(dem.severidade.values, 25))
        rot_h = 'quartil inferior de severidade'
    lin = []
    for mat in MATERIAIS:
        for rep in ['eGeMAPS'] + list(MODELOS):
            X = F[rep + '|' + mat][mh]
            if np.isnan(X).all(axis=1).mean() > 0.3:
                continue
            p = oof(limpa(X), None, idade[mh], 'reg', CAND.get(rep, CAND_EMB))
            a = idade[mh]
            lin.append({'grupo': rot_h, 'n': int(mh.sum()), 'material': mat, 'representação': rep,
                        'R²': round(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2), 3),
                        'MAE (anos)': round(np.mean(np.abs(a - p)), 1),
                        'MAE prevendo a média': round(np.mean(np.abs(a - a.mean())), 1)})
    R['idade'] = pd.DataFrame(lin); R['idade'].to_csv(sp('B24_idade_grupo_saudavel.csv'), index=False)
    print(R['idade'].to_string(index=False))
    R['seg'] = pd.DataFrame([{
        'arquivos': len(SEG),
        '/a/ encontrado': int(SEG['vogal início (s)'].notna().sum()),
        'duração mediana do /a/ (s)': round(float((SEG['vogal fim (s)'] - SEG['vogal início (s)']).median()), 2),
        'fala encadeada encontrada': int(SEG['fala início (s)'].notna().sum()),
        'duração mediana da fala (s)': round(float((SEG['fala fim (s)'] - SEG['fala início (s)']).median()), 2)}])
    relatorio(R, sp('relatorio_bloco24.html'), pasta)
    print('\nrelatório: %s\ntempo: %.1f min\n✅ Bloco 24 completo'
          % (sp('relatorio_bloco24.html'), (time.time() - t0) / 60))


CSS = """
body{background:#000;color:#fff;font:14px/1.6 'Segoe UI',Roboto,Arial,sans-serif;margin:0;padding:34px 28px;}
h1{font-size:22px;margin:0 0 4px;}h2{font-size:16px;margin:32px 0 10px;border-bottom:1px solid #fff;padding-bottom:6px;}
.sub{color:#bbb;font-size:12px;margin-bottom:22px;}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:13px;}
th{background:#fff;color:#000;text-align:left;padding:7px 9px;font-weight:700;}
td{padding:6px 9px;border-bottom:1px solid #444;color:#fff;font-variant-numeric:tabular-nums;}
tr:nth-child(even) td{background:#111;}.nota{color:#ccc;font-size:12.5px;}
"""


def relatorio(R, caminho, pasta):
    esc = lambda s: _html.escape(str(s))

    def tab(k):
        d = R.get(k)
        if d is None or not len(d):
            return '<p class="nota">(não calculado)</p>'
        return '<table><tr>%s</tr>%s</table>' % (
            ''.join('<th>%s</th>' % esc(c) for c in d.columns),
            ''.join('<tr>%s</tr>' % ''.join('<td>%s</td>' % esc(v) for v in r) for r in d.values))
    H = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Bloco 24</title>',
         '<style>%s</style></head><body>' % CSS,
         '<h1>Bloco 24 · PVQD como segunda base · versão 5</h1>',
         '<div class="sub">%s · %s</div>' % (time.strftime('%d/%m/%Y %H:%M'), esc(pasta)),
         '<h2>1. Composição</h2>', tab('comp'),
         '<p class="nota">Spearman entre idade e severidade CAPE-V: %.3f</p>' % R.get('rho', np.nan),
         '<h2>Segmentação</h2>', tab('seg'),
         '<p class="nota">Fronteiras arquivo a arquivo em B24_segmentos.csv.</p>',
         '<h2>2–3. Baseline demográfico e representações acústicas</h2>', tab('tab'),
         '<p class="nota">Δ: representação sozinha menos idade+sexo. Ganho: representação '
         'com idade e sexo menos idade+sexo. Intervalos por bootstrap de participantes; '
         'uma gravação por participante.</p>',
         '<h2>5. Contraste embedding − eGeMAPS</h2>', tab('contr'),
         '<h2>6. Amostra pareada por sexo e idade (± %d anos)</h2>' % CALIPER, tab('par_info'), tab('par'),
         '<p class="nota">Cada caso com disfonia foi pareado ao controle livre do mesmo sexo com a '
         'idade mais próxima, dentro da tolerância. Nessa amostra a idade deixa de separar os grupos, '
         'e a referência é o acaso (AUC 0,5). A linha de idade + sexo fica só como controle: um valor '
         'abaixo de 0,5 ali é o artefato conhecido da validação cruzada quando a covariável não tem '
         'sinal, e por isso ela não serve de referência para o ganho.</p>',
         '<h2>4. Idade prevista no grupo de referência</h2>', tab('idade'),
         '</body></html>']
    open(caminho, 'w', encoding='utf-8').write('\n'.join(H))


if __name__ == '__main__':
    main()
