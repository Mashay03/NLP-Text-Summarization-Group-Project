# Final human review

Use [human_review_final.csv](human_review_final.csv) as the team's final review record. Ratings refer to the exact generated summary on the same row.

The sheet contains 150 rated summaries. Both raters confirmed their scores for the 17 updated Indonesian Gemma summaries. Run `python src/final_review.py` from the repository root to identify models by article ID and exact summary text and regenerate the three evaluation tables.
