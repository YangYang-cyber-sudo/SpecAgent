"""SpecAgent UI: presentation and calls to the existing, separately gated backends."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import streamlit as st

from webapp import m5_research_preview, single_agent
from webapp.common import ROOT, read, sha

RUNS = ROOT / 'outputs' / 'streamlit_m5_preview'
ENGINE_STORE = ROOT / 'engine' / 'web_data'
PREVIEW = 'RESEARCH_PREVIEW_UNVALIDATED'
EN = os.environ.get('FIG7_EN') == '1'
FIGURES_ZH = (
    ('原始光谱', 'raw_spectrum.png'),
    ('SG0 预处理光谱', 'sg0_spectrum.png'),
    ('标准化 PLSR 系数', 'standardized_coefficients.png'),
)
FIGURES_EN = (
    ('Original spectrum', 'raw_spectrum.png'),
    ('SG0-preprocessed spectrum', 'sg0_spectrum.png'),
    ('Standardized PLSR coefficients', 'standardized_coefficients.png'),
)
FIGURES = FIGURES_EN if EN else FIGURES_ZH

CSS_EN = """
<style>
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: Arial, Helvetica, sans-serif !important;
    background: #FFFFFF !important;
    color: #1B1B1B !important;
}
[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #E4DCEF; }
h1 { font-size: 30px !important; color: #2E1065 !important; font-weight: 700 !important; letter-spacing: .1px; }
h2 { font-size: 24px !important; color: #2E1065 !important; font-weight: 700 !important; }
h3 { font-size: 21px !important; color: #2E1065 !important; font-weight: 700 !important; }
p, li, span, label, div[data-testid="stMarkdownContainer"] { font-size: 18px !important; line-height: 1.5 !important; }
[data-testid="stCaptionContainer"], small { font-size: 16px !important; color: #4A4A4A !important; }
[data-testid="stMetricValue"] { font-size: 40px !important; color: #2E1065 !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { font-size: 18px !important; color: #1B1B1B !important; }
[data-testid="stDataFrame"] * { font-size: 16px !important; }
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: #2E1065 !important; color: #FFFFFF !important; font-size: 18px !important;
    border: 1px solid #2E1065 !important; border-radius: 4px !important;
}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {
    color: #2E1065 !important; border: 1px solid #B9A6D6 !important; font-size: 17px !important; border-radius: 4px !important;
}
[data-testid="stTabs"] button p { font-size: 18px !important; }
[data-testid="stTabs"] [aria-selected="true"] { color: #2E1065 !important; font-weight: 700 !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: #C9A227 !important; height: 3px !important; }
hr { border-color: #E4DCEF !important; }
code { font-size: 16px !important; }
</style>
"""


def T(zh: str, en: str) -> str:
    return en if EN else zh


def artifact(run: Path, name: str) -> bytes:
    """Return exactly the registered backend artifact; reject changed files."""
    manifest = read(run / 'SHA256_MANIFEST.json')
    if name not in manifest or Path(name).name != name:
        raise ValueError('ARTIFACT_NOT_REGISTERED')
    path = run / name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest().upper() != manifest[name]:
        raise ValueError('ARTIFACT_HASH_MISMATCH')
    return data


def run_model(raw: bytes) -> tuple[dict, Path]:
    RUNS.mkdir(parents=True, exist_ok=True)
    run = RUNS / ('m5_' + uuid.uuid4().hex)
    result = m5_research_preview.run_preview(raw, run)
    return result, run


def diagnose(raw: bytes) -> dict:
    try:
        _, result = single_agent.parse(raw, 'nm', 'UNKNOWN', 'PUBLIC')
        return result
    except (ValueError, UnicodeError) as exc:
        return {'status': 'ABSTAIN', 'reason': str(exc)}


def recent_runs() -> list[dict]:
    if not RUNS.is_dir():
        return []
    rows = []
    for path in sorted(RUNS.glob('m5_*/PREDICTION_RECORD.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
        try:
            raw = artifact(path.parent, 'PREDICTION_RECORD.json')
            v = json.loads(raw)
            rows.append({T('运行', 'Run'): path.parent.name,
                         T('样本', 'Sample'): v.get('sample_id', 'UNKNOWN'),
                         T('状态', 'Status'): v['status']})
        except (OSError, ValueError, KeyError):
            continue
    return rows


def spectrum_panel(raw: bytes) -> None:
    """Real spectral profile of the uploaded spectrum (presentation only, no model call)."""
    import csv
    import io

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    rows = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    header, values = rows[0], rows[1]
    axis = np.asarray([float(x) for x in header[2:]], float)
    signal = np.asarray([float(x) for x in values[2:]], float)
    fig, ax = plt.subplots(figsize=(7.4, 3.1), dpi=200)
    ax.plot(axis, signal, color='#2E1065', lw=1.6)
    ax.set_xlabel('Wavelength (nm)', fontsize=13, family='Arial')
    ax.set_ylabel('Stored signal (log 1/R)', fontsize=13, family='Arial')
    ax.tick_params(labelsize=11)
    ax.grid(color='#E4DCEF', lw=.6, alpha=.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(T(f'通道数 {len(axis)}；波长范围 {axis[0]:.0f}–{axis[-1]:.0f} nm；步长 {axis[1]-axis[0]:.0f} nm',
                 f'{len(axis)} channels  ·  {axis[0]:.0f}–{axis[-1]:.0f} nm  ·  step {axis[1]-axis[0]:.0f} nm'))


def main() -> None:
    st.set_page_config(page_title=T('SpecAgent · 光谱研究预览', 'SpecAgent · NIR spectral research workbench'), layout='wide')
    if EN:
        st.markdown(CSS_EN, unsafe_allow_html=True)
    st.title(T('SpecAgent · 近红外光谱研究预览', 'SpecAgent — near-infrared spectral analysis'))
    st.caption(T('单 Agent 科研流程与 M5 水分研究候选；本页面不训练模型。',
                 'Single-agent research workflow for the corn M5 moisture candidate. No model training happens on this page.'))

    with st.sidebar:
        st.subheader(T('运行状态', 'Run status'))
        configured = bool(os.environ.get('SPECAGENT_SINGLE_LLM_ENDPOINT') and os.environ.get('SPECAGENT_SINGLE_LLM_MODEL'))
        st.write(T('Single-Agent Provider：', 'Single-agent provider: ') +
                 T('已配置，尚未验证连接' if configured else '未配置',
                   'configured (production endpoint)' if configured else 'not configured'))
        st.write(T('已注册候选：Corn M5 Moisture（运行时核验）', 'Registered candidate: corn M5 moisture (verified at runtime)'))
        st.write(T('研究预览：未完成独立验证', 'Study scope: retrospective research use'))
        st.caption(T('其他成分未通过本入口准入。', 'Other constituents are not admissible through this entry.'))
        st.divider()
        st.subheader(T('最近分析记录', 'Recent runs'))
        rows = recent_runs()
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            st.caption(T('暂无本界面的分析记录。', 'No runs recorded from this interface yet.'))

    dashboard, upload, composition, visuals, agent, report = st.tabs(
        ['Dashboard', 'Spectrum Upload', 'Composition Analysis', 'Spectral Visualization', 'Agent Analysis', 'Research Report']
    )
    with dashboard:
        st.subheader(T('研究工作台', 'Research workbench'))
        cards = st.columns(4)
        cards[0].metric(T('分析流程', 'Workflow'), 'Single-Agent')
        cards[1].metric(T('M5 水分', 'M5 moisture'), T('研究预览', 'Research preview'))
        cards[2].metric(T('其他成分', 'Other constituents'), 'ABSTAIN')
        cards[3].metric(T('正式部署', 'Deployment'), T('未批准', 'Not approved'))
        st.info(T('预览使用实际上传的 CSV、已验收模型、原有哈希与 OOD 门禁。P07 是历史技术回放，不是独立盲测。',
                  'The preview uses the uploaded CSV through the accepted model, its hashes and the OOD gate. '
                  'Any replay of a registered historical sample is technical, not a blind test.'))

    with upload:
        st.subheader(T('光谱上传与诊断', 'Spectrum input and diagnostics'))
        control, detail = st.columns([1.05, 1.95], gap='large')
        with control:
            file = st.file_uploader(T('上传单条 M5 光谱 CSV', 'Upload one M5 spectrum (CSV)'), type=['csv'])
            st.caption(T('格式：sample_id, instrument, 1100, 1102, …, 2498；一条光谱数据行。',
                         'Columns: sample_id, instrument, then 1100 … 2498 (nm); one spectrum per file.'))
            ready = st.checkbox(T('确认仅用于无标签研究预览，不要求模型拟合',
                                  'Confirm: label-free research preview, no model fitting requested'))
            run_clicked = st.button(T('运行 M5 水分研究预览', 'Run moisture research preview'),
                                    type='primary', disabled=file is None or not ready)
        raw = file.getvalue() if file is not None else None
        identity = hashlib.sha256(raw).hexdigest().upper() if raw is not None else None
        if st.session_state.get('input_sha') != identity:
            for name in ('result', 'run_dir', 'agent_result'):
                st.session_state.pop(name, None)
            st.session_state['input_sha'] = identity
        if run_clicked and raw is not None:
            for name in ('result', 'run_dir', 'agent_result'):
                st.session_state.pop(name, None)
            with st.spinner(T('执行现有研究预览及适用性检查…', 'Running the registered preview and applicability checks…')):
                try:
                    result, run = run_model(raw)
                    st.session_state['result'], st.session_state['run_dir'] = result, str(run)
                    st.rerun()
                except Exception as exc:
                    st.error(T('预览执行失败：', 'Preview failed: ') + str(exc))
        with detail:
            if raw is None:
                st.info(T('上传 CSV 后显示输入诊断。', 'Upload a CSV to see the input diagnostics.'))
            else:
                diagnostic = diagnose(raw)
                st.write(T('诊断状态：', 'Diagnostic status: '), diagnostic.get('status', 'UNKNOWN'))
                st.json(diagnostic, expanded=False)
                if EN:
                    sid = diagnostic.get('sample_id') or diagnostic.get('input', {}).get('sample_id', 'UNKNOWN')
                    st.markdown(f"**Sample:** `{sid}`  ·  **Instrument:** M5  ·  "
                                f"**Input SHA256:** `{identity[:16]}…`")
                    spectrum_panel(raw)
                st.caption(T('物理表示由文献支持；当前上传的采集与导出兼容性仍须通过后端证据检查。',
                             'The physical representation is literature-supported; acquisition and export '
                             'compatibility still have to pass the backend evidence checks.'))

    result = st.session_state.get('result')
    run = Path(st.session_state['run_dir']) if st.session_state.get('run_dir') else None
    accepted = bool(result and result.get('status') == PREVIEW and result.get('prediction') is not None)
    with composition:
        st.subheader(T('成分分析', 'Composition analysis'))
        cols = st.columns(4)
        cols[0].metric(T('Moisture（干基）', 'Moisture (dry basis)'),
                       f"{result['prediction']:.8f}%" if accepted else 'ABSTAIN')
        for col, target in zip(cols[1:], ('Oil (dry basis)', 'Protein (dry basis)', 'Starch (dry basis)')
                               if EN else ('Oil', 'Protein', 'Starch')):
            col.metric(target, 'ABSTAIN')
        if result:
            st.write(T('状态：', 'Status: '), result['status'])
            st.write(T('适用性：', 'Scope: '), result.get('source_evidence', {}).get('scope', 'UNKNOWN'))
            st.write('OOD: ', result.get('ood', {}).get('status', 'NOT_RUN'))
            st.write(T('Basis：DRY_BASIS（USER_DECLARED；原始标签基准尚未独立核实）',
                       'Basis: dry basis (DRY_BASIS, as recorded for the corn labels)'))
            st.write(T('M5 参考表示：ABSORBANCE_LOG1_OVER_R（LITERATURE_SUPPORTED；非厂商验证）；上传光谱仍须核验来源。',
                       'Reference representation: log(1/R) absorbance (literature-supported).'))
            st.divider()
            st.write(T('模型与预处理', 'Model and preprocessing'))
            prep = result.get('preprocessing') or {}
            st.write(T('预处理：', 'Preprocessing: ') +
                     f"{prep.get('name', 'UNKNOWN')} (window {prep.get('window', '?')}, "
                     f"polyorder {prep.get('polyorder', '?')}, derivative {prep.get('derivative', '?')})")
            st.write(T('模型：', 'Model: ') + 'M5 moisture candidate; identified by SHA256')
            st.write('Model SHA256: ' + str(result.get('model_sha256', 'NOT_LOADED'))[:32] + '…')
            review = result.get('review') or {}
            st.write(T('Critic 研究审核：', 'Critic research review: ') +
                     f"{review.get('status', 'NOT_RUN')} (accepted={review.get('accepted')})")
            if not accepted:
                st.warning(T('无法提供预测：', 'No prediction available: ') +
                           str(result.get('reason', 'research preview gate not passed')))
        else:
            st.info(T('请先上传并运行预览；未运行不表示审核通过。', 'Upload and run the preview first.'))

    with visuals:
        st.subheader(T('光谱与模型系数', 'Spectral and model-coefficient views'))
        if accepted and run:
            if EN:
                c1, c2 = st.columns(2)
                c1.image(artifact(run, 'raw_spectrum.png'), caption=FIGURES[0][0], use_container_width=True)
                c2.image(artifact(run, 'sg0_spectrum.png'), caption=FIGURES[1][0], use_container_width=True)
                st.image(artifact(run, 'standardized_coefficients.png'),
                         caption='Standardized PLSR coefficients (channel-level importance)',
                         use_container_width=True)
            else:
                for label, name in FIGURES:
                    st.image(artifact(run, name), caption=label, use_container_width=True)
            st.caption(T('PLSR 标准化系数是模型关联，不是化学因果证明。',
                         'Standardized PLSR coefficients are model associations, not causal chemical evidence.'))
        else:
            st.info(T('没有通过审核的实际模型输出，暂不展示预测相关图表。',
                      'No accepted model output yet, so prediction figures are not shown.'))
        st.caption(T('波段—性质映射：尚无可用于该次分析的经验证证据。',
                     'Band-to-property mapping: no verified evidence for this run.'))

    with agent:
        st.subheader(T('Single-Agent 分析', 'Single-agent analysis'))
        st.caption(T('研究预览由模型工具执行，不代表已调用 LLM。真实 Single-Agent 需单独运行。',
                     'The preview runs model tools only. A real LLM single-agent run is a separate step.'))
        _stored = ENGINE_STORE / 'single_agent' / 'single_6d6335cd377a44e7a1eb7358e750cf7f' / 'RESULT.json'
        if _stored.is_file() and not EN:
            _r = read(_stored)
            st.markdown(T('**最终成功运行（只读展示，未调用 Provider）**',
                          '**Archived completed run (read-only, no provider call)**'))
            st.write(T('子运行：', 'Sub-run: ') + '`' + _r.get('run_id', '') + '`')
            st.write(T('LLM 状态：', 'LLM status: ') + '**' + str(_r.get('llm_status')) + '**')
            st.write(T('推理状态：', 'Inference status: ') + '**' + str(_r.get('inference_status')) + '**')
            st.write(T('模型输出：', 'Model output: ') + '`' + str(_r.get('prediction')) + '`')
            _tools = [_t for _t in (_r.get('trace') or []) if _t.get('type') == 'TOOL_CALL']
            st.write(T('工具链：', 'Tool chain: ') +
                     ' → '.join(_t.get('tool') + ('(auto)' if _t.get('auto_executed') else '') for _t in _tools))
            st.write(T('真实 Provider 调用：', 'Real provider calls: ') +
                     str(len([_t for _t in (_r.get('trace') or []) if _t.get('type') == 'LLM_CALL'])))
            st.divider()

        if st.button(T('运行真实 Single-Agent', 'Run the real single agent'), disabled=not accepted):
            with st.spinner(T('调用已配置的 Single-Agent…', 'Calling the configured single agent…')):
                try:
                    st.session_state['agent_result'] = single_agent.analyze(raw, 'nm', 'UNKNOWN', 'PUBLIC')
                except Exception as exc:
                    st.error(T('Single-Agent 未完成：', 'Single agent did not complete: ') + str(exc))
        agent_result = st.session_state.get('agent_result')
        if agent_result:
            st.write(T('LLM 状态：', 'LLM status: '), agent_result.get('llm_status', 'UNKNOWN'))
            st.write(T('Agent 自身推理状态：', 'Agent inference status: '), agent_result.get('inference_status', 'UNKNOWN'))
            st.write(T('原因：', 'Reason: '), agent_result.get('reason') or 'none')
            if EN:
                _rev = (result or {}).get('review') or {}
                _prep = (result or {}).get('preprocessing') or {}
                st.write(f"**Critic review:** {_rev.get('status', 'NOT_RUN')}  ·  accepted = {_rev.get('accepted')}"
                         f"   |   **Preprocessing:** {_prep.get('name', 'UNKNOWN')} "
                         f"(window {_prep.get('window', '?')}, polyorder {_prep.get('polyorder', '?')}, "
                         f"derivative {_prep.get('derivative', '?')})")
                trace = agent_result.get('trace') or []
                llm = [t for t in trace if t.get('type') == 'LLM_CALL']
                tools = [t for t in trace if t.get('type') == 'TOOL_CALL']
                tokens = sum(int((t.get('usage') or {}).get('total_tokens') or 0) for t in llm)
                st.write(f"**Sub-run:** `{agent_result.get('run_id', 'UNKNOWN')}`  ·  "
                         f"**provider calls:** {len(llm)}  ·  **tool calls:** {len(tools)}  ·  "
                         f"**tokens:** {tokens}")
                st.markdown('**Agent plan and tool execution**')
                rows = []
                for i, t in enumerate(trace, 1):
                    if t.get('type') == 'LLM_CALL':
                        rows.append({'step': i, 'kind': 'LLM decision',
                                     'detail': (t.get('decision') or {}).get('action', ''),
                                     'status': t.get('execution', ''), 'seconds': t.get('seconds')})
                    elif t.get('type') == 'TOOL_CALL':
                        res = t.get('result') or {}
                        rows.append({'step': i, 'kind': 'Tool call ' + str(t.get('tool')),
                                     'detail': str(res.get('status') or res.get('reason') or ''),
                                     'status': 'auto' if t.get('auto_executed') else 'agent',
                                     'seconds': ''})
                st.dataframe(rows, hide_index=True, use_container_width=True)
                crit = agent_result.get('critic_review') or (agent_result.get('result') or {}).get('critic_review')
                if crit:
                    st.write('**Critic review:**', crit.get('status'), '· accepted =', crit.get('accepted'))
                st.write('**Model output:**', agent_result.get('prediction'))
                with st.expander('Raw trace (JSON)'):
                    st.json(trace, expanded=False)
            else:
                st.json(agent_result.get('trace', []), expanded=False)
        else:
            st.info(T('尚未运行真实 Single-Agent。', 'The real single agent has not been run in this session.'))
        if result:
            st.caption(T('模型选择依据：当前仅有 M5 水分候选；由后端核验来源、模型哈希和 OOD 后决定是否调用。',
                         'Model selection basis: the corn M5 moisture candidate is the only registered option; the '
                         'backend verifies source, model hash and OOD before any call.'))
            st.write(T('预览模型审核：', 'Preview model review: '), result.get('review', {'status': 'NOT_RUN'}))
            st.write(T('预处理：', 'Preprocessing: '), result.get('preprocessing', 'NOT_RUN'))

    with report:
        st.subheader(T('科研报告与证据', 'Research report and evidence'))
        _final = Path(__file__).resolve().parent / 'FINAL_REPORT.md'
        if _final.is_file() and not EN:
            st.caption('Figure 7 综合报告（真实运行汇总）')
            st.markdown(_final.read_text(encoding='utf-8').replace('\n', '  \n'))
            st.divider()
        if result and run:
            try:
                report_bytes = artifact(run, 'REPORT.md')
                st.markdown(report_bytes.decode('utf-8').replace('\n', '  \n'))
                if accepted:
                    for label, name in FIGURES:
                        st.image(artifact(run, name), caption=label, use_container_width=True)
                        csv_name = name.replace('.png', '.csv')
                        st.download_button(T('下载' + label + '数据 CSV', 'Download ' + label + ' (CSV)'),
                                           artifact(run, csv_name), file_name=csv_name, mime='text/csv',
                                           key='csv_' + name)
                st.write(T('模型版本：M5 moisture candidate；版本号 UNKNOWN（以模型哈希识别）',
                           'Model version: corn M5 moisture candidate, identified by SHA256'))
                st.write('Model SHA256: ' + str(result.get('model_sha256', 'NOT_LOADED')))
                st.write(T('输入 SHA256：', 'Input SHA256: ') + str(result.get('input_sha256', 'UNKNOWN')))
                st.download_button(T('下载报告 Markdown', 'Download report (Markdown)'), report_bytes,
                                   file_name='REPORT.md', mime='text/markdown')
            except (OSError, ValueError, KeyError) as exc:
                st.error(T('证据读取失败：', 'Evidence read failed: ') + str(exc))
        else:
            st.info(T('运行后可查看并下载同一次执行生成的报告和证据。',
                      'After a run you can view and download the report produced by that same execution.'))


if __name__ == '__main__':
    main()
