.PHONY: help run test clean

help:
	@echo "Targets:"
	@echo "  make run   - run the three INT8 experiments (needs data/model.safetensors)"
	@echo "  make test  - run unit tests and check recorded results"
	@echo "  make clean - remove generated results"

run:
	python3 -m int8test.run_experiments

test:
	python3 -m unittest discover -s verification -v

clean:
	rm -f results/*.csv results/*.json results/*.png
