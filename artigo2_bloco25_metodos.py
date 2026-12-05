# ═══════════════════════════════════════════════════════════════════════
#  BLOCO 25 — pendências dos Métodos (Revisor 1)            versão 1
#
#  1. TABELA 2 exata: falantes, gravações, idade média, DP e faixa por
#     grupo e sexo, direto do a2_index.pkl. Sai pronta em LaTeX.
#  2. ÁUDIOS: procura sozinho os arquivos da SVD em todos os discos
#     (não precisa passar --audio).
#  3. AS 235 SAUDÁVEIS FORA: para cada sessão, quais tarefas existem no
#     disco e se ela está na lista de vogais. Dá o motivo da exclusão.
#  4. DURAÇÃO DA FRASE: AUC com IC, ganho sobre idade+sexo, correlação
#     com idade, e o contraste embedding − eGeMAPS com a duração como
#     covariável dos dois lados. Mesmo protocolo do artigo (5 × 5 dobras
#     por falante, PCA aninhado, 2000 bootstraps), usando as funções do
#     bloco 23.
#
#  Uso (Anaconda Prompt), com este arquivo e o bloco 23 em Downloads:
#      python "%USERPROFILE%\Downloads\artigo2_bloco25_metodos.py"
#  Acha sozinho a pasta svd_cache. Saída: relatorio_bloco25.html e
#  B25_*.csv em svd_cache\artigo2_saida.
# ═══════════════════════════════════════════════════════════════════════
import os, sys, re, glob, time, string, importlib.util, html as _html
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VERSAO = 1
AQUI = os.path.dirname(os.path.abspath(__file__))
TAREFAS = re.compile(r'^(\d+)-(phrase|satz|[aiu]_(n|h|l|lhl)|iau)(-egg)?\.(wav|nsp|egg)$', re.I)
PULA = {'windows', 'program files', 'program files (x86)', 'programdata', 'appdata',
        '$recycle.bin', 'system volume information', 'anaconda3', 'miniconda3',
        'site-packages', 'node_modules', '.git', '.cache', 'library', 'msocache'}


def carrega_b23():
    cands = [os.path.join(AQUI, 'artigo2_bloco23_revisor.py')]
    cands += glob.glob(os.path.join(AQUI, 'artigo2_bloco23_revisor*.py'))
    cands += glob.glob(os.path.join(os.path.expanduser('~'), '**', 'artigo2_bloco23_revisor*.py'),
                       recursive=True)
    for c in cands:
        if os.path.exists(c):
            spec = importlib.util.spec_from_file_location('b23', c)
            m = importlib.util.module_from_spec(spec)
            sys.argv = [sys.argv[0]]
            spec.loader.exec_module(m)
            print('funções do bloco 23: %s' % c)
            return m
    print('PARE. Não achei artigo2_bloco23_revisor.py. Deixe-o na mesma pasta deste arquivo.')
    sys.exit(1)


def acha_audios(raizes_extra):
    """Mapa sessão -> lista de nomes de arquivo, varrendo todos os discos."""
    raizes = list(dict.fromkeys(r for r in raizes_extra if r and os.path.isdir(r)))
    raizes += ['%s:\\' % L for L in string.ascii_uppercase if os.path.exists('%s:\\' % L)]
    if not raizes or os.name != 'nt':
        raizes.append(os.path.expanduser('~'))
    porsessao, pastas, vistos = {}, {}, set()
    t0 = time.time()
    for r in raizes:
        print('  varrendo %s ...' % r, flush=True)
        for raiz, dirs, arqs in os.walk(r):
            dirs[:] = [d for d in dirs if d.lower() not in PULA and not d.startswith('.')]
            achou = 0
            for a in arqs:
                m = TAREFAS.match(a)
                if m:
                    p = os.path.join(raiz, a)
                    rp = os.path.normcase(os.path.realpath(p))
                    if rp in vistos:
                        continue
                    vistos.add(rp); achou += 1
                    porsessao.setdefault(int(m.group(1)), []).append(p)
            if achou:
                pastas[raiz] = pastas.get(raiz, 0) + achou
    print('  %d arquivos da SVD em %d pastas (%.1f min)'
          % (len(vistos), len(pastas), (time.time() - t0) / 60))
    return porsessao, pastas


def tarefas_de(arqs):
    nomes = [os.path.basename(a).lower() for a in arqs]
    frase = any(re.search(r'-(phrase|satz)', n) for n in nomes)
    vog = sorted({TAREFAS.match(n).group(2).lower() for n in nomes
                  if TAREFAS.match(n) and TAREFAS.match(n).group(2).lower()[0] in 'aiu'})
    return frase, vog


def main():
    t0 = time.time()
    print('=' * 68 + '\nBLOCO 25 — pendências dos Métodos · versão %d\n' % VERSAO + '=' * 68)
    b = carrega_b23()

    pm = b.acha_todos('svd_information.csv')
    if not pm:
        print('PARE. Não achei svd_information.csv.'); sys.exit(1)
    META = b.le_csv(pm[0]).dropna(subset=['talkerid']).drop_duplicates('sessionid').copy()
    META['sessionid'] = META.sessionid.astype(int)
    META['label'] = (META.sessiontype == 'p').astype(int)
    META['data'] = pd.to_datetime(META.sessiondate, errors='coerce')
    META['ano'] = META.data.dt.year
    MM = META.set_index('sessionid')

    idx, DIR = None, None
    for p in b.acha_todos('a2_index.pkl'):
        try:
            d = pd.read_pickle(p)
        except Exception:
            continue
        if {'task', 'label'} <= set(d.columns):
            idx, DIR = d.copy(), os.path.dirname(os.path.abspath(p))
            if glob.glob(os.path.join(DIR, 'emb_*_L4.npy')):
                break
    if idx is None:
        print('PARE. Não achei a2_index.pkl.'); sys.exit(1)
    SAIDA = os.path.join(DIR, 'artigo2_saida'); os.makedirs(SAIDA, exist_ok=True)
    sp = lambda n: os.path.join(SAIDA, n)
    dp = lambda n: os.path.join(DIR, n)
    print('dados: %s\nsaída: %s' % (DIR, SAIDA))

    ses, melhor, conc = set(MM.index), None, -1
    opc = {}
    if 'speaker_id' in idx.columns:
        opc['speaker_id'] = np.array([b.so_digitos(v) for v in idx.speaker_id.values])
    cw = b.col_wav(idx)
    if cw:
        opc['wav'] = np.array([b.so_digitos(b.base_wav(w).split('-')[0]) for w in idx[cw].values])
    for nome, v in opc.items():
        dentro = np.isin(v, list(ses))
        if dentro.any():
            c = float(np.mean(MM.label.reindex(v).values[dentro] == idx.label.values[dentro]))
            if c > conc:
                melhor, conc = v, c
    if melhor is None or conc < 0.999:
        print('PARE. Índice não bate com os metadados (%.1f%%).' % (100 * conc)); sys.exit(1)
    idx['sessionid'] = melhor
    for c in ('talkerid', 'talkersex', 'talkerage', 'ano', 'pathologies'):
        idx[c] = MM[c].reindex(idx.sessionid).values
    mv, mp = (idx.task == 'vowel').values, (idx.task == 'phrase').values
    IV, IP = idx[mv].reset_index(drop=True), idx[mp].reset_index(drop=True)
    R = {}

    # ═══════════════════ 1. TABELA 2 ══════════════════════════════════════
    b.secao('1. TABELA 2 (subcorpus pareado)')
    lin, tex = [], []
    grupos = [('Healthy, female', 0, 'w'), ('Healthy, male', 0, 'm'),
              ('Pathological, female', 1, 'w'), ('Pathological, male', 1, 'm'),
              ('Healthy, all', 0, None), ('Pathological, all', 1, None)]
    for rot, lab, sx in grupos:
        m = (IV.label == lab) & ((IV.talkersex == sx) if sx else True)
        d = IV[m]; mf = (IP.label == lab) & ((IP.talkersex == sx) if sx else True)
        a = d.talkerage.astype(float)
        lin.append({'grupo': rot, 'falantes': d.talkerid.nunique(),
                    'gravações vogal': len(d), 'gravações frase': int(mf.sum()),
                    'idade média': round(a.mean(), 1), 'DP': round(a.std(), 1),
                    'mín': int(a.min()), 'máx': int(a.max()),
                    'idade média por falante': round(d.groupby('talkerid').talkerage.mean().mean(), 1)})
        if rot.startswith('Healthy, all'):
            tex.append('\\midrule')
        tex.append('%s & %d & %d & %.1f & %.1f & %d--%d \\\\'
                   % (rot, d.talkerid.nunique(), len(d), a.mean(), a.std(), a.min(), a.max()))
    T2 = pd.DataFrame(lin); print(T2.to_string(index=False))
    print('\nlinhas LaTeX:\n' + '\n'.join(tex))
    T2.to_csv(sp('B25_tabela2.csv'), index=False)
    open(sp('B25_tabela2.tex'), 'w', encoding='utf-8').write('\n'.join(tex) + '\n')
    R['T2'], R['T2tex'] = T2, '\n'.join(tex)

    # ═══════════════════ 2. ÁUDIOS ════════════════════════════════════════
    b.secao('2. PROCURANDO OS ÁUDIOS DA SVD EM TODOS OS DISCOS')
    extra = [DIR, os.path.dirname(DIR)]
    if cw:
        for w in idx[cw].values[:200]:
            extra.append(os.path.dirname(str(w)))
    porsessao, pastas = acha_audios(extra)
    top = sorted(pastas.items(), key=lambda kv: -kv[1])[:10]
    R['pastas'] = pd.DataFrame(top, columns=['pasta', 'arquivos'])
    print(R['pastas'].to_string(index=False))
    if cw:
        print('exemplos de caminho no índice:', list(idx[cw].values[:3]))

    # ═══════════════════ 3. AS SAUDÁVEIS FORA ══════════════════════════════
    b.secao('3. SESSÕES SAUDÁVEIS FORA DO SUBCORPUS')
    vall = pd.read_pickle(dp('a2_vowel_all_index.pkl'))
    nvall = set(b.so_digitos(v) for v in vall.speaker_id.values) if 'speaker_id' in vall.columns else set()
    dentro = set(idx.sessionid)
    H = META[META.label == 0].copy()
    H['no_subcorpus'] = H.sessionid.isin(dentro)
    lin = []
    for _, r in H.iterrows():
        arqs = porsessao.get(int(r.sessionid), [])
        frase, vog = tarefas_de(arqs)
        if not porsessao:
            mot = 'áudios da SVD não encontrados em nenhum disco'
        elif not arqs:
            mot = 'nenhum arquivo da sessão no disco'
        elif frase and vog:
            mot = 'tem frase e vogais'
        elif vog:
            mot = 'só vogais (sem a frase)'
        elif frase:
            mot = 'só a frase (sem vogais)'
        else:
            mot = 'arquivos sem tarefa reconhecida'
        lin.append({'sessionid': int(r.sessionid), 'talkerid': int(r.talkerid),
                    'sexo': r.talkersex, 'idade': r.talkerage, 'ano': r.ano,
                    'no_subcorpus': bool(r.no_subcorpus),
                    'na_lista_de_vogais': int(r.sessionid) in nvall,
                    'arquivos': len(arqs), 'vogais no disco': ' '.join(vog), 'situação': mot})
    A = pd.DataFrame(lin); A.to_csv(sp('B25_saudaveis.csv'), index=False)
    cruz = pd.crosstab(A['situação'], A.no_subcorpus.map({True: 'no subcorpus', False: 'fora'}))
    cruz2 = pd.crosstab(A.na_lista_de_vogais, A.no_subcorpus.map({True: 'no subcorpus', False: 'fora'}))
    print(cruz.to_string()); print(); print(cruz2.to_string())
    R['A'] = cruz.reset_index(); R['A2'] = cruz2.reset_index()
    fora = A[~A.no_subcorpus]
    R['A3'] = fora.groupby(['ano', 'sexo']).size().unstack(fill_value=0).reset_index()
    print(R['A3'].to_string(index=False))

    # ═══════════════════ 4. DURAÇÃO DA FRASE ══════════════════════════════
    b.secao('4. DURAÇÃO DA FRASE')
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    dur = np.full(len(IP), np.nan)
    for i, s_ in enumerate(IP.sessionid.values):
        for a in porsessao.get(int(s_), []):
            n = os.path.basename(a).lower()
            if re.search(r'-(phrase|satz)\.(wav|nsp)$', n):
                try:
                    if sf is not None:
                        dur[i] = sf.info(a).duration
                    else:
                        import wave
                        with wave.open(a) as w:
                            dur[i] = w.getnframes() / w.getframerate()
                    break
                except Exception:
                    continue
    cob = np.isfinite(dur).mean()
    print('duração obtida para %.1f%% das frases do subcorpus' % (100 * cob))
    if cob < 0.9:
        print('cobertura insuficiente: parte 4 não calculada.')
    else:
        dur = b.limpa(dur[:, None])[:, 0]
        y = IP.label.values.astype(int); g = IP.talkerid.values
        DEM = np.c_[IP.talkerage.values.astype(float), (IP.talkersex == 'm').values.astype(float)]
        lin = []
        for grupo, m in (('saudáveis', y == 0), ('patológicos', y == 1)):
            lin.append({'grupo': grupo, 'duração média (s)': round(dur[m].mean(), 2),
                        'DP': round(dur[m].std(ddof=1), 2),
                        'Spearman com idade': round(spearmanr(IP.talkerage.values[m], dur[m])[0], 3)})
        R['D1'] = pd.DataFrame(lin); print(R['D1'].to_string(index=False))
        ref, aref, _ = b.sonda(None, DEM, y, g)
        s, a, _ = b.sonda(None, dur[:, None], y, g)
        sd, ad, _ = b.sonda(None, np.c_[DEM, dur], y, g)
        R['D2'] = pd.DataFrame([
            {'modelo': 'duração sozinha', 'AUC': b.f3(a), 'IC 95%': b.fic(*b.ic_auc(s, y, g))},
            {'modelo': 'idade + sexo', 'AUC': b.f3(aref), 'IC 95%': b.fic(*b.ic_auc(ref, y, g))},
            {'modelo': 'idade + sexo + duração', 'AUC': b.f3(ad),
             'IC 95%': b.fdif(*b.ic_dif(sd, ref, y, g)[:3]) + ' sobre idade+sexo'}])
        print(R['D2'].to_string(index=False))
        G_phr = pd.read_pickle(dp('a2_egemaps_phrase.pkl')).reindex(idx[mp].index)
        Xg = b.limpa(G_phr.values)
        lin = []
        for ctrl_nome, C in (('duração', dur[:, None]), ('idade + sexo + duração', np.c_[DEM, dur])):
            se, ae, _ = b.sonda(Xg, C, y, g, b.CAND_EG)
            for t in b.MODELOS:
                L = sorted(glob.glob(dp('emb_%s_layers_*_L4.npy' % t)))
                if not L:
                    continue
                X = np.load(L[0])[mp]
                s_, a_, _ = b.sonda(X, C, y, g, b.CAND_EMB)
                d_, lo, hi, p = b.ic_dif(s_, se, y, g)
                lin.append({'covariáveis': ctrl_nome, 'contraste': '%s − eGeMAPS' % b.NOME[t],
                            'AUC modelo': round(a_, 3), 'AUC eGeMAPS': round(ae, 3),
                            'diferença [IC 95%]': b.fdif(d_, lo, hi), 'p': round(p, 4)})
                print(lin[-1], flush=True)
        R['D3'] = pd.DataFrame(lin)
        for k_, n_ in (('D1', 'B25_duracao_idade.csv'), ('D2', 'B25_duracao_auc.csv'),
                       ('D3', 'B25_duracao_contraste.csv')):
            R[k_].to_csv(sp(n_), index=False)

    relatorio(R, sp('relatorio_bloco25.html'))
    print('\n' + '=' * 68)
    print('relatório: %s' % sp('relatorio_bloco25.html'))
    print('tempo    : %.1f min' % ((time.time() - t0) / 60))
    print('✅ Bloco 25 completo · versão %d' % VERSAO)


CSS = """body{background:#000;color:#fff;font:14px/1.6 'Segoe UI',Roboto,Arial,sans-serif;
margin:0;padding:34px 28px;}h1{font-size:22px;margin:0 0 4px;}
h2{font-size:16px;margin:32px 0 10px;border-bottom:1px solid #fff;padding-bottom:6px;}
.sub{color:#bbb;font-size:12px;margin-bottom:22px;}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:13px;}
th{background:#fff;color:#000;text-align:left;padding:7px 9px;font-weight:700;}
td{padding:6px 9px;border-bottom:1px solid #444;color:#fff;font-variant-numeric:tabular-nums;}
tr:nth-child(even) td{background:#111;}
pre{background:#111;color:#fff;border:1px solid #fff;padding:12px;font-size:12.5px;overflow:auto;}"""


def relatorio(R, caminho):
    esc = lambda s: _html.escape(str(s))

    def tab(k):
        d = R.get(k)
        if d is None or not len(d):
            return '<p class="sub">(não calculado nesta rodada)</p>'
        h = '<tr>' + ''.join('<th>%s</th>' % esc(c) for c in d.columns) + '</tr>'
        return '<table>%s%s</table>' % (h, ''.join(
            '<tr>' + ''.join('<td>%s</td>' % esc(v) for v in r) + '</tr>' for r in d.values))
    H = ['<!doctype html><meta charset="utf-8"><title>Bloco 25 · versão %d</title>' % VERSAO,
         '<style>%s</style>' % CSS,
         '<h1>Bloco 25 · pendências dos Métodos · versão %d</h1>' % VERSAO,
         '<div class="sub">%s</div>' % time.strftime('%Y-%m-%d %H:%M'),
         '<h2>1. Tabela 2</h2>', tab('T2'), '<pre>%s</pre>' % esc(R.get('T2tex', '')),
         '<h2>2. Pastas com áudios da SVD</h2>', tab('pastas'),
         '<h2>3. Sessões saudáveis: situação dos arquivos</h2>', tab('A'),
         '<h2>3b. Na lista de vogais</h2>', tab('A2'),
         '<h2>3c. Saudáveis fora, por ano e sexo</h2>', tab('A3'),
         '<h2>4. Duração da frase por grupo</h2>', tab('D1'),
         '<h2>4b. Duração como preditor</h2>', tab('D2'),
         '<h2>4c. Contraste com duração como covariável</h2>', tab('D3')]
    open(caminho, 'w', encoding='utf-8').write('\n'.join(H))


if __name__ == '__main__':
    main()
