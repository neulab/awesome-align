import pickle
from types import SimpleNamespace
from unittest.mock import patch

import torch

from awesome_align.run_align import LineByLineTextDataset, find_offsets, word_align


def test_empty_partitions_do_not_duplicate_the_next_pair(tmp_path):
    path = tmp_path / "bitext"
    rows = ["long " * 100 + "||| 文\n", "b ||| c\n"]
    path.write_text("".join(rows), encoding="utf-8")
    offsets = find_offsets(path, 4)
    assert offsets[1] == offsets[2]
    dataset = LineByLineTextDataset(None, path, offsets)
    output = []
    with patch.object(dataset, "process_line", side_effect=lambda worker, line: line):
        for worker in range(4):
            with patch("torch.utils.data.get_worker_info", return_value=SimpleNamespace(id=worker)):
                output.extend(dataset)
    assert output == rows


def test_worker_collator_can_be_pickled(tmp_path):
    path = tmp_path / "bitext"
    path.write_text("a ||| b\n", encoding="utf-8")
    args = SimpleNamespace(
        data_file=path,
        num_workers=2,
        batch_size=2,
        device="cpu",
        output_file=tmp_path / "output",
        output_prob_file=None,
        output_word_file=None,
    )

    with patch("awesome_align.run_align.DataLoader", return_value=[]) as loader:
        word_align(
            args,
            SimpleNamespace(to=lambda device: None, eval=lambda: None),
            SimpleNamespace(pad_token_id=7),
        )
    collate = pickle.loads(pickle.dumps(loader.call_args[1]["collate_fn"]))
    rows = [
        (0, torch.tensor([1]), torch.tensor([2, 3]), [], [], [], []),
        (0, torch.tensor([4, 5]), torch.tensor([6]), [], [], [], []),
    ]
    batch = collate(rows)
    assert batch[1].tolist() == [[1, 7], [4, 5]]
    assert batch[2].tolist() == [[2, 3], [6, 7]]
