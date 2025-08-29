# save as run_batch.py at project root
from core.document_processor import process_batch_parallel, ProcessingConfig

if __name__ == '__main__':  # REQUIRED for Windows multiprocessing
    # Configure for speed
    config = ProcessingConfig(
        detect_max_side=510,
        parallel_batch=False,  # Disable batch parallelism  
        enable_profiling=True,  # Enable timing
        n_workers=4
    )

    # Process only JPEGs
    process_batch_parallel(
        input_dir="input_images",
        output_dir="output_images",
        include_extensions=(".jpg", ".jpeg", ".JPG", ".JPEG"),
        padding=10,
        config=config
    )
    print("Batch processing completed.")