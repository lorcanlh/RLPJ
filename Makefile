# From the pj directory. No target starts a new training run.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := $(CURDIR)$(if $(PYTHONPATH),:$(PYTHONPATH))
export PYTHON
.PHONY: help check test example demo analyze report slides verify notebook classroom package
help:
	@printf '%s\n' 'make check      使用 Python 标准库核对项目文件和实验数据' \
	  'make example    查看第 17 页的配对测试记录（测试种子 20002）' \
	  'make demo       使用选定的 IQN 模型复现并核对这两个回合' \
	  'make test       运行单元测试' 'make analyze    重新计算补充实验的统计量和交互图表数据' \
	  'make report     使用 XeLaTeX 编译项目报告并生成逐页预览' \
	  'make slides     使用 Playwright 生成幻灯片和讲稿的 HTML 与 PDF 版本' \
	  'make verify     核对实验结果、报告和展示材料' 'make notebook   更新包含实验数据的 Notebook' \
	  'make classroom  生成 dist/RL-Classroom.zip' \
	  'make package    生成课堂放映包和完整提交包，需提供根据验证集选定的模型权重'
check:
	$(PYTHON) scripts/check_repository.py
test:
	$(PYTHON) -m pytest -q
example:
	$(PYTHON) scripts/replay_pair.py --records-only
demo:
	$(PYTHON) scripts/replay_pair.py
analyze:
	$(PYTHON) scripts/analyze_risk_controls.py
	$(PYTHON) scripts/analyze_tradeoff.py
	$(PYTHON) scripts/analyze_ppo.py
	$(PYTHON) scripts/evaluate_iqn_replication.py --analyze-only
	$(PYTHON) scripts/plot_tradeoff.py
report:
	$(PYTHON) scripts/compile_report.py
slides:
	node scripts/export_classroom.cjs
verify: check
	$(PYTHON) scripts/final_verification.py
notebook:
	$(PYTHON) scripts/build_results_notebook.py
classroom:
	$(PYTHON) scripts/package_course.py --classroom-only
package: check
	$(PYTHON) scripts/package_course.py
