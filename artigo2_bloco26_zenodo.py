# ═══════════════════════════════════════════════════════════════════════
#  BLOCO 26 — 235 exclusões e duração da frase, pela SVD do Zenodo
#                                                           versão 1
#  Os áudios da SVD não estão mais no disco. Este bloco lê a cópia
#  oficial da base no Zenodo (registro 16874898) SEM baixar os 38 GB:
#  abre só o índice de cada zip pela rede e puxa apenas os arquivos
#  necessários.
#
#  1. healthy.zip: lista as tarefas de cada sessão saudável na base
#     oficial. Mostra se as 235 excluídas têm ou não as vogais.
#  2. Extrai só a frase das 1.260 gravações do subcorpus (healthy.zip e
#     os zips dos cinco diagnósticos), uns poucos centenas de MB.
#  3. Duração da frase: AUC com IC, ganho sobre idade+sexo, correlação
#     com idade, e o contraste embedding − eGeMAPS com a duração como
#     covariável. Mesmo protocolo do artigo (funções do bloco 23).
#
#  Uso (Anaconda Prompt), com este arquivo e o bloco 23 em Downloads:
#      python "%USERPROFILE%\Downloads\artigo2_bloco26_zenodo.py"
#  Instala sozinho o pacote remotezip se faltar. Saída em
#  svd_cache\artigo2_saida\relatorio_bloco26.html. As frases ficam em
#  svd_cache\frases_zenodo e não são baixadas de novo numa 2ª rodada.
# ═══════════════════════════════════════════════════════════════════════
import os, sys, re, glob, time, struct, subprocess, importlib.util, html as _html
from urllib.parse import quote
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VERSAO = 1
AQUI = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get('B26_BASE', 'https://zenodo.org/records/16874898/files/%s?download=1')
ZIPS = {0: ['healthy.zip'],
        1: ['Hyperfunktionelle Dysphonie.zip', 'Laryngitis.zip', 'Rekurrensparese.zip',
            'Stimmlippenpolyp.zip', 'Phonationsknötchen.zip']}
PADRAO = re.compile(r'^(\d+)-(phrase|satz|[aiu]_(?:n|h|l|lhl)|iau)\.(wav|nsp)$', re.I)


def garante_remotezip():
    try:
        import remotezip  # noqa
    except ImportError:
        print('instalando remotezip ...', flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'remotezip'])
    from remotezip import RemoteZip
    return RemoteZip


def baixa_inteiro(url, destino):
    import requests
    tmp = destino + '.part'
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0)); feito, t0 = 0, time.time()
        with open(tmp, 'wb') as f:
            for bloco in r.iter_content(1 << 22):
                f.write(bloco); feito += len(bloco)
                if total and time.time() - t0 > 15:
                    print('    %.0f%% de %.1f GB' % (100 * feito / total, total / 1e9), flush=True)
                    t0 = time.time()
    os.replace(tmp, destino)


def abre_zip(RemoteZip, z, DIR):
    """Lê o zip pela rede; se o servidor recusar, baixa inteiro uma vez."""
    import zipfile
    url = BASE % quote(z)
    local = os.path.join(DIR, 'zenodo_zips', z)
    if os.path.exists(local):
        return zipfile.ZipFile(local)
    for kw in ({}, {'support_suffix_range': False}):
        try:
            return RemoteZip(url, timeout=120, **kw)
        except Exception as e:
            erro = e
    print('  leitura parcial recusada em %s (%r); baixando o zip inteiro ...' % (z, erro), flush=True)
    try:
        os.makedirs(os.path.dirname(local), exist_ok=True)
        baixa_inteiro(url, local)
        return zipfile.ZipFile(local)
    except Exception as e:
        print('  falhou %s: %r' % (z, e))
        return None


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


def duracao_nsp(caminho):
    """Duração de um .nsp (formato Kay CSL): chunk HEDR/HDR8 com taxa e nº de amostras."""
    b = open(caminho, 'rb').read(4096)
    for tag in (b'HEDR', b'HDR8'):
        i = b.find(tag)
        if i >= 0:
            sr, n = struct.unpack('<ii', b[i + 8 + 20:i + 8 + 28])
            if 4000 <= sr <= 200000 and n > 0:
                return n / float(sr)
    return np.nan


def duracao(caminho):
    if caminho.lower().endswith('.wav'):
        try:
            import soundfile as sf
            return sf.info(caminho).duration
        except Exception:
            import wave
            with wave.open(caminho) as w:
                return w.getnframes() / float(w.getframerate())
    return duracao_nsp(caminho)


def main():
    t0 = time.time()
    print('=' * 68 + '\nBLOCO 26 — SVD do Zenodo · versão %d\n' % VERSAO + '=' * 68)
    RemoteZip = garante_remotezip()
    b = carrega_b23()

    pm = b.acha_todos('svd_information.csv')
    META = b.le_csv(pm[0]).dropna(subset=['talkerid']).drop_duplicates('sessionid').copy()
    META['sessionid'] = META.sessionid.astype(int)
    META['label'] = (META.sessiontype == 'p').astype(int)
    META['ano'] = pd.to_datetime(META.sessiondate, errors='coerce').dt.year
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
    FR = os.path.join(DIR, 'frases_zenodo'); os.makedirs(FR, exist_ok=True)
    sp = lambda n: os.path.join(SAIDA, n)
    dp = lambda n: os.path.join(DIR, n)
    ses = set(MM.index); melhor, conc = None, -1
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
    idx['sessionid'] = melhor
    for c in ('talkerid', 'talkersex', 'talkerage'):
        idx[c] = MM[c].reindex(idx.sessionid).values
    mp = (idx.task == 'phrase').values
    IP = idx[mp].reset_index(drop=True)
    alvo = set(int(s) for s in IP.sessionid.values)
    R = {}

    # ═══════════ 1. índices dos zips ═════════════════════════════════════
    b.secao('1. LENDO OS ÍNDICES DOS ZIPS NO ZENODO')
    conteudo, onde = {}, {}
    zips_abertos = {}
    for lab, nomes in ZIPS.items():
        for z in nomes:
            rz = abre_zip(RemoteZip, z, DIR)
            if rz is None:
                if lab == 0:
                    print('PARE. Não consegui abrir healthy.zip nem baixando inteiro.'); sys.exit(1)
                continue
            zips_abertos[z] = rz
            n = 0
            for info in rz.infolist():
                m = PADRAO.match(os.path.basename(info.filename))
                if m and not info.filename.lower().endswith('-egg.wav'):
                    s_ = int(m.group(1)); n += 1
                    conteudo.setdefault(s_, set()).add(m.group(2).lower())
                    if m.group(2).lower() in ('phrase', 'satz'):
                        onde.setdefault(s_, []).append((z, info.filename))
            print('  %-34s %6d arquivos de áudio' % (z, n), flush=True)

    # ═══════════ 2. as saudáveis fora ════════════════════════════════════
    b.secao('2. SESSÕES SAUDÁVEIS NA BASE OFICIAL')
    dentro = set(int(s) for s in idx.sessionid)
    H = META[META.label == 0]
    lin = []
    for _, r in H.iterrows():
        t = conteudo.get(int(r.sessionid), set())
        vog = sorted(x for x in t if x[0] in 'aiu')
        frase = bool(t & {'phrase', 'satz'})
        if not t:
            sit = 'sessão ausente do healthy.zip'
        elif frase and len(vog) >= 13:
            sit = 'frase e as 13 vogais'
        elif frase and vog:
            sit = 'frase e vogais incompletas'
        elif frase:
            sit = 'só a frase, nenhuma vogal'
        elif vog:
            sit = 'vogais sem a frase'
        else:
            sit = 'sem tarefa reconhecida'
        lin.append({'sessionid': int(r.sessionid), 'sexo': r.talkersex, 'ano': r.ano,
                    'grupo': 'no subcorpus' if int(r.sessionid) in dentro else 'fora',
                    'nº de vogais': len(vog), 'tem frase': frase, 'situação': sit})
    A = pd.DataFrame(lin); A.to_csv(sp('B26_saudaveis_zenodo.csv'), index=False)
    R['A'] = pd.crosstab(A['situação'], A.grupo).reset_index()
    R['A2'] = A.groupby('grupo')['nº de vogais'].describe()[['count', 'mean', 'min', 'max']].round(1).reset_index()
    print(R['A'].to_string(index=False)); print(R['A2'].to_string(index=False))

    # ═══════════ 3. extrai só as frases do subcorpus ═════════════════════
    b.secao('3. EXTRAINDO AS FRASES DO SUBCORPUS')
    caminho = {}
    faltam = sorted(alvo)
    for k, s_ in enumerate(faltam):
        locs = onde.get(s_, [])
        locs = sorted(locs, key=lambda zl: (not zl[1].lower().endswith('.wav')))
        for z, fn in locs:
            destino = os.path.join(FR, os.path.basename(fn))
            if not os.path.exists(destino):
                try:
                    with zips_abertos[z].open(fn) as fi, open(destino, 'wb') as fo:
                        fo.write(fi.read())
                except Exception as e:
                    print('  erro em %s: %r' % (fn, e)); continue
            caminho[s_] = destino
            break
        if (k + 1) % 100 == 0:
            print('  %d/%d sessões' % (k + 1, len(faltam)), flush=True)
    print('frase obtida para %d de %d sessões do subcorpus' % (len(caminho), len(alvo)))

    # ═══════════ 4. duração ══════════════════════════════════════════════
    b.secao('4. DURAÇÃO DA FRASE')
    dur = np.array([duracao(caminho[int(s_)]) if int(s_) in caminho else np.nan
                    for s_ in IP.sessionid.values], float)
    cob = np.isfinite(dur).mean()
    print('duração para %.1f%% das gravações de frase' % (100 * cob))
    if cob >= 0.9:
        dur = b.limpa(dur[:, None])[:, 0]
        y = IP.label.values.astype(int); g = IP.talkerid.values
        DEM = np.c_[IP.talkerage.values.astype(float), (IP.talkersex == 'm').values.astype(float)]
        lin = []
        for grupo, m in (('saudáveis', y == 0), ('patológicos', y == 1)):
            lin.append({'grupo': grupo, 'duração média (s)': round(dur[m].mean(), 2),
                        'DP': round(dur[m].std(ddof=1), 2),
                        'mín': round(dur[m].min(), 2), 'máx': round(dur[m].max(), 2),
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
        print(R['D2'].to_string(index=False), flush=True)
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
                            'AUC modelo': round(float(a_), 3), 'AUC eGeMAPS': round(float(ae), 3),
                            'diferença [IC 95%]': b.fdif(d_, lo, hi), 'p': round(p, 4)})
                print(lin[-1], flush=True)
        R['D3'] = pd.DataFrame(lin)
        for k_, n_ in (('D1', 'B26_duracao_idade.csv'), ('D2', 'B26_duracao_auc.csv'),
                       ('D3', 'B26_duracao_contraste.csv')):
            R[k_].to_csv(sp(n_), index=False)
    else:
        print('cobertura insuficiente: parte 4 não calculada.')

    relatorio(R, sp('relatorio_bloco26.html'))
    print('\n' + '=' * 68)
    print('relatório: %s' % sp('relatorio_bloco26.html'))
    print('tempo    : %.1f min' % ((time.time() - t0) / 60))
    print('✅ Bloco 26 completo · versão %d' % VERSAO)


CSS = """body{background:#000;color:#fff;font:14px/1.6 'Segoe UI',Roboto,Arial,sans-serif;
margin:0;padding:34px 28px;}h1{font-size:22px;margin:0 0 4px;}
h2{font-size:16px;margin:32px 0 10px;border-bottom:1px solid #fff;padding-bottom:6px;}
.sub{color:#bbb;font-size:12px;margin-bottom:22px;}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:13px;}
th{background:#fff;color:#000;text-align:left;padding:7px 9px;font-weight:700;}
td{padding:6px 9px;border-bottom:1px solid #444;color:#fff;font-variant-numeric:tabular-nums;}
tr:nth-child(even) td{background:#111;}"""


def relatorio(R, caminho):
    esc = lambda s: _html.escape(str(s))

    def tab(k):
        d = R.get(k)
        if d is None or not len(d):
            return '<p class="sub">(não calculado nesta rodada)</p>'
        h = '<tr>' + ''.join('<th>%s</th>' % esc(c) for c in d.columns) + '</tr>'
        return '<table>%s%s</table>' % (h, ''.join(
            '<tr>' + ''.join('<td>%s</td>' % esc(v) for v in r) + '</tr>' for r in d.values))
    H = ['<!doctype html><meta charset="utf-8"><title>Bloco 26 · versão %d</title>' % VERSAO,
         '<style>%s</style>' % CSS,
         '<h1>Bloco 26 · SVD do Zenodo · versão %d</h1>' % VERSAO,
         '<div class="sub">%s</div>' % time.strftime('%Y-%m-%d %H:%M'),
         '<h2>1. Sessões saudáveis na base oficial</h2>', tab('A'),
         '<h2>1b. Número de vogais por sessão</h2>', tab('A2'),
         '<h2>2. Duração da frase por grupo</h2>', tab('D1'),
         '<h2>2b. Duração como preditor</h2>', tab('D2'),
         '<h2>2c. Contraste com duração como covariável</h2>', tab('D3')]
    open(caminho, 'w', encoding='utf-8').write('\n'.join(H))


if __name__ == '__main__':
    main()
