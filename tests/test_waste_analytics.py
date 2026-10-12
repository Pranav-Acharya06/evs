from src.waste_analytics import WasteType, build_waste_summary, summarize_waste_distribution


def test_build_waste_summary_prioritizes_e_waste():
    summary = build_waste_summary(
        item_counts={
            "plastic_bottle": 12,
            "food_waste": 5,
            "cell_phone": 3,
            "paper": 4,
        },
        segment_length_m=100.0,
        strip_width_m=2.0,
        normalization_factor=20.0,
    )

    assert summary.total_items == 24
    assert summary.category_breakdown[WasteType.DRY_WASTE].count == 16
    assert summary.category_breakdown[WasteType.WET_WASTE].count == 5
    assert summary.category_breakdown[WasteType.E_WASTE].count == 3
    assert summary.category_breakdown[WasteType.DRY_WASTE].share_percent == 66.67
    assert summary.category_breakdown[WasteType.E_WASTE].priority_score > summary.category_breakdown[WasteType.DRY_WASTE].priority_score
    assert summary.category_breakdown[WasteType.WET_WASTE].priority_score < summary.category_breakdown[WasteType.E_WASTE].priority_score


def test_summarize_waste_distribution_returns_total_percentages():
    result = summarize_waste_distribution(
        {
            WasteType.DRY_WASTE: 4,
            WasteType.WET_WASTE: 1,
            WasteType.E_WASTE: 1,
        }
    )

    assert result[WasteType.DRY_WASTE].share_percent == 66.67
    assert result[WasteType.WET_WASTE].share_percent == 16.67
    assert result[WasteType.E_WASTE].share_percent == 16.66
    assert round(sum(v.share_percent for v in result.values()), 2) == 100.0
