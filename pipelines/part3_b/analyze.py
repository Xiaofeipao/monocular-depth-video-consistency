"""本方向只读结果分析入口。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.common.analysis.runtime import run_cli
from src.part3_b.analysis import analyze_b

if __name__ == '__main__':
    run_cli('direction_b', {'scales': ('b', analyze_b)}, 'scales',
            ['pipelines/part3_b/analyze.py', 'src/part3_b/analysis.py'])
