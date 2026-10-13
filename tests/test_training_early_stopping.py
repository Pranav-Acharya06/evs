from types import SimpleNamespace

from src.trainer import Trainer


def test_resume_keeps_best_epoch_and_full_precision_fitness(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,metrics/mAP50-95(B)\n1,0.1\n2,0.2\n3,0.19\n4,0.3\n"
    )
    trainer = SimpleNamespace(
        resume=True, csv=csv_path, start_epoch=3, best_fitness=0.200001,
        stopper=SimpleNamespace(patience=5, best_epoch=0, best_fitness=0),
    )
    Trainer._restore_early_stopping(trainer)
    assert trainer.stopper.best_epoch == 2
    assert trainer.stopper.best_fitness == 0.200001
    assert trainer.stopper.patience == 5
