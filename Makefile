SHELL := /bin/bash

.PHONY: setup resources app demo cpu-demo

setup:
	bash scripts/setup_artalk.sh --yes

resources:
	bash build_resources.sh

app:
	python inference.py --run_app

demo:
	python inference.py -a demo/eng1.wav -s natural_0 --clip_length 500

cpu-demo:
	python inference.py -a demo/eng1.wav -s natural_0 --clip_length 500 --device cpu --no_gaga

