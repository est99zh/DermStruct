# Example Commands

These commands are templates. Replace dataset paths with local paths before running.

```bash
python scripts/step0_dataset_audit.py --dataset_dir /path/to/primary_dataset
python scripts/step1_train_classification_models.py --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf
python scripts/step3_extract_embeddings_and_centroids.py --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf --split test
python scripts/step4_compute_similarity_matrices.py --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf
python scripts/step5_primary_disease_structure_discovery.py --model mobilenet_v3
python scripts/step6_cross_model_structure_filtering.py --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf --primary_model mobilenet_v3
python scripts/step8_diagnostic_error_association.py --primary_model mobilenet_v3
python scripts/step9_evidence_based_output_refinement.py --primary_model mobilenet_v3
```
