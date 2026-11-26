"""Use the packaged DOCX renderer with a Word-exported PDF on Windows.

The selected runtime ships no LibreOffice on Windows. The Word export is made
by export_word_qa.ps1; the packaged renderer still performs the PNG QA stage.
"""
from pathlib import Path
import importlib.util
import os
import shutil

ROOT=Path(__file__).resolve().parents[2]
RUNTIME=Path.home()/'.cache/codex-runtimes/codex-primary-runtime'
SKILL=Path.home()/'.codex/plugins/cache/openai-primary-runtime/documents/26.1123.11515/skills/documents'
spec=importlib.util.spec_from_file_location('packaged_docx_renderer',SKILL/'render_docx.py')
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
pdf=ROOT/'tmp/report_qa/report.pdf'
assert pdf.is_file()
def existing_pdf(doc_path,user_profile,convert_tmp_dir,stem,verbose=False):
    return str(pdf),'PDF exported by installed Microsoft Word because runtime LibreOffice is unavailable on Windows.'
renderer.convert_to_pdf=existing_pdf
os.environ['PATH']=str(RUNTIME/'dependencies/native/poppler/Library/bin')+os.pathsep+os.environ.get('PATH','')
doc=next((ROOT/'docs/bao_cao').glob('Bao_cao_*.docx'))
paths=renderer.rasterize(str(doc),str(ROOT/'tmp/report_qa/pages'),150,False,False)
print('Rendered',len(paths),'pages with packaged render_docx.py')
