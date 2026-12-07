#!/usr/bin/env python3
"""项目命令入口；任务实现位于src/part1_a/coverage_study.py。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.part1_a.coverage_study import main

if __name__ == "__main__":
    main()
