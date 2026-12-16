uv run python pretrain.py ShiFT ecg2 -p configs/ecg2config.yml -s 1 --evaluate supervised
uv run python pretrain.py ShiFT harth -p configs/harthconfig.yml -s 1 --evaluate supervised
uv run python pretrain.py ShiFT pamap2 -p configs/pamap2config.yml -s 1 --evaluate supervised
uv run python pretrain.py ShiFT skoda -p configs/skodaconfig.yml -s 1 --evaluate supervised
uv run python pretrain.py ShiFT sleepm -p configs/sleepmconfig.yml -s 1 --evaluate supervised
uv run python pretrain.py ShiFT wisdm2 -p configs/wisdm2config.yml -s 1 --evaluate supervised


uv run python launch_all.py
uv run python evaluate_all.py
uv run python evaluate_clustering.py