.PHONY: test demo bench fault-replay serve

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m suburban_regen_replay.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m suburban_regen_replay.cli bench --items 800

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m suburban_regen_replay.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m suburban_regen_replay.cli serve --host 0.0.0.0 --port 8000
