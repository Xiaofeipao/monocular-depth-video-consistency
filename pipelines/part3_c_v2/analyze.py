"""本方向只读结果分析入口。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.common.analysis.runtime import run_cli
from src.part3_c_v2.analysis import analyze_c, analyze_cases

if __name__ == '__main__':
    run_cli('direction_c_v2', {'tables': ('c', analyze_c), 'cases': ('c-cases', analyze_cases)}, 'tables',
            ['pipelines/part3_c_v2/analyze.py', 'src/part3_c_v2/analysis.py'])
