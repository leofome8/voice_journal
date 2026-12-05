# ═══════════════════════════════════════════════════════════════════════
#  BLOCO 27 — fusões da Tabela 6 com a definição original      versão 1
#
#  O bloco 23 fez as fusões (modelo + eGeMAPS) com um PCA único sobre
#  [embedding, eGeMAPS]. O artigo (bloco 15, Tabela S7 original, tabelas
#  de fusão e Suplemento S6) define a fusão de outro jeito: o embedding
#  passa pelo PCA e os 88 eGeMAPS entram padronizados DEPOIS, ao lado das
#  covariáveis. Este bloco refaz só as 6 linhas de fusão da Tabela 6, com
#  essa definição, com idade+sexo e com idade+sexo+data, e confere com os
#  valores da S7 original (0.921/0.904/0.909 na vogal, 0.915/0.916/0.913
#  na frase). Mesmo protocolo do artigo: 5 × 5 dobras por falante, PCA
#  aninhado, 2000 bootstraps.
#
#  Uso (Anaconda Prompt), com este arquivo e o bloco 23 em Downloads:
#      python "%USERPROFILE%\Downloads\artigo2_bloco27_fusoes.py"
#  Saída: svd_cache\artigo2_saida\relatorio_bloco27.html, B27_fusoes.csv
#  e B27_fusoes.tex (linhas prontas para a Tabela 6).
# ═══════════════════════════════════════════════════════════════════════
import os, sys, glob, time, importlib.util, html as _html
import numpy as np
import pandas as pd

VERSAO = 1
AQUI = os.path.dirname(os.path.abspath(__file__))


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


def main():
    t0 = time.time()
    print('=' * 68 + '\nBLOCO 27 — fusões da Tabela 6 · versão %d\n' % VERSAO + '=' * 68)
    b = carrega_b23()

    META = b.le_csv(b.acha_todos('svd_information.csv')[0])
    META = META.dropna(subset=['talkerid']).drop_duplicates('sessionid').copy()
    META['sessionid'] = META.sessionid.astype(int)
    META['label'] = (META.sessiontype == 'p').astype(int)
    META['anos'] = (pd.to_datetime(META.sessiondate, errors='coerce') - b.DATA0).dt.days / 365.25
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
    SAIDA = os.path.join(DIR, 'artigo2_saida'); os.makedirs(SAIDA, exist_ok=True)
    sp = lambda n: os.path.join(SAIDA, n)
    dp = lambda n: os.path.join(DIR, n)

    ses, melhor, conc, opc = set(MM.index), None, -1, {}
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
        print('PARE. Índice não bate com os metadados.'); sys.exit(1)
    idx['sessionid'] = melhor
    for c in ('talkerid', 'talkersex', 'talkerage', 'anos'):
        idx[c] = MM[c].reindex(idx.sessionid).values
    mv, mp = (idx.task == 'vowel').values, (idx.task == 'phrase').values
    T = {'vogal': idx[mv].reset_index(drop=True), 'frase': idx[mp].reset_index(drop=True)}

    vall = pd.read_pickle(dp('a2_vowel_all_index.pkl'))
    G_phr = pd.read_pickle(dp('a2_egemaps_phrase.pkl')).reindex(idx[mp].index)
    G_vall = pd.read_pickle(dp('a2_egemaps_vowel_all.pkl')).reindex(vall.index)
    Xg = {'frase': b.limpa(G_phr.values),
          'vogal': b.limpa(pd.DataFrame(G_vall.values, index=vall.speaker_id.values)
                           .groupby(level=0).mean().reindex(idx.speaker_id.values[mv]).values)}
    EMB = {}
    for t in b.MODELOS:
        a = sorted(glob.glob(dp('emb_%s_vowagg_L4.npy' % t)))
        L = sorted(glob.glob(dp('emb_%s_layers_*_L4.npy' % t)))
        if a and L:
            EMB[t] = {'vogal': np.load(a[0]), 'frase': np.load(L[0])[mp]}
    print('modelos: %s' % ', '.join(b.NOME[t] for t in EMB))

    linhas, tex = [], []
    for tk in ('vogal', 'frase'):
        D = T[tk]
        y, g = D.label.values.astype(int), D.talkerid.values
        DEM = np.c_[D.talkerage.values.astype(float), (D.talkersex == 'm').values.astype(float)]
        DAT = D.anos.values.astype(float)[:, None]
        b.secao('%s: referências demográficas' % b.TAREFA_EN[tk])
        ref1, a_r1, _ = b.sonda(None, DEM, y, g)
        ref2, a_r2, _ = b.sonda(None, np.c_[DEM, DAT], y, g)
        print('  idade+sexo %.3f | idade+sexo+data %.3f' % (a_r1, a_r2), flush=True)
        for t in EMB:
            nome = b.NOME[t + '+egemaps']
            s1, a1, k1 = b.sonda(EMB[t][tk], np.c_[Xg[tk], DEM], y, g, b.CAND_EMB)
            s2, a2, k2 = b.sonda(EMB[t][tk], np.c_[Xg[tk], DEM, DAT], y, g, b.CAND_EMB)
            d1, l1, h1, p1 = b.ic_dif(s1, ref1, y, g)
            d2, l2, h2, p2 = b.ic_dif(s2, ref2, y, g)
            ref_s7 = b.REF_S7.get((tk, t + '+egemaps'))
            linhas.append({'tarefa': b.TAREFA_EN[tk], 'representação': nome,
                           'AUC com idade+sexo': round(a1, 3), 'S7 original': ref_s7,
                           'ganho': b.fdif(d1, l1, h1), 'p ganho': p1,
                           'AUC com idade+sexo+data': round(a2, 3),
                           'ganho (com data)': b.fdif(d2, l2, h2), 'p ganho (com data)': p2,
                           'componentes (mediana)': int(np.median(k1))})
            tex.append('%s & %s & %.3f & %s & %.3f & %s \\\\'
                       % ({'vogal': 'Vowel', 'frase': 'Sentence'}[tk], nome, a1,
                          ('%+.3f [%+.3f, %+.3f]' % (d1, l1, h1)), a2,
                          ('%+.3f [%+.3f, %+.3f]' % (d2, l2, h2))))
            print('  %-24s %.3f (S7 original %s) ganho %s | +data %.3f ganho %s'
                  % (nome, a1, ref_s7, b.fdif(d1, l1, h1), a2, b.fdif(d2, l2, h2)), flush=True)
    F = pd.DataFrame(linhas)
    F.to_csv(sp('B27_fusoes.csv'), index=False)
    open(sp('B27_fusoes.tex'), 'w', encoding='utf-8').write('\n'.join(tex) + '\n')
    print('\nlinhas LaTeX:\n' + '\n'.join(tex))
    Fh = F.copy()
    for c in ('p ganho', 'p ganho (com data)'):
        Fh[c] = Fh[c].map(lambda v: '< 0.001' if v < 0.001 else '%.3f' % v)
    relatorio(Fh, '\n'.join(tex), sp('relatorio_bloco27.html'))
    print('\n' + '=' * 68)
    print('relatório: %s' % sp('relatorio_bloco27.html'))
    print('tempo    : %.1f min' % ((time.time() - t0) / 60))
    print('✅ Bloco 27 completo · versão %d' % VERSAO)


CSS = """body{background:#000;color:#fff;font:14px/1.6 'Segoe UI',Roboto,Arial,sans-serif;
margin:0;padding:34px 28px;}h1{font-size:22px;margin:0 0 4px;}
h2{font-size:16px;margin:32px 0 10px;border-bottom:1px solid #fff;padding-bottom:6px;}
.sub{color:#bbb;font-size:12px;margin-bottom:22px;}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:13px;}
th{background:#fff;color:#000;text-align:left;padding:7px 9px;font-weight:700;}
td{padding:6px 9px;border-bottom:1px solid #444;color:#fff;font-variant-numeric:tabular-nums;}
tr:nth-child(even) td{background:#111;}
pre{background:#111;color:#fff;border:1px solid #fff;padding:12px;font-size:12.5px;overflow:auto;}"""


def relatorio(F, tex, caminho):
    esc = lambda s: _html.escape(str(s))
    h = '<tr>' + ''.join('<th>%s</th>' % esc(c) for c in F.columns) + '</tr>'
    corpo = ''.join('<tr>' + ''.join('<td>%s</td>' % esc(v) for v in r) + '</tr>' for r in F.values)
    open(caminho, 'w', encoding='utf-8').write('\n'.join([
        '<!doctype html><meta charset="utf-8"><title>Bloco 27 · versão %d</title>' % VERSAO,
        '<style>%s</style>' % CSS,
        '<h1>Bloco 27 · fusões da Tabela 6 · versão %d</h1>' % VERSAO,
        '<div class="sub">%s · embedding no PCA, eGeMAPS padronizado depois, como no artigo</div>'
        % time.strftime('%Y-%m-%d %H:%M'),
        '<h2>Fusões com idade e sexo, e com idade, sexo e data</h2>',
        '<table>%s%s</table>' % (h, corpo),
        '<h2>Linhas para a Tabela 6</h2>', '<pre>%s</pre>' % esc(tex)]))


if __name__ == '__main__':
    main()
