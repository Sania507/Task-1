# Task-1"""
PySpark Analytics on Large Dataset - Demonstrating Scalability
This script showcases PySpark's capabilities for distributed data processing
with various analytics operations on a large-scale dataset.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, sum as spark_sum, avg, count, max as spark_max, 
    min as spark_min, stddev, percentile_approx, when, 
    year, month, dayofmonth, round as spark_round
)
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType, StringType, TimestampType
from datetime import datetime, timedelta
import random
import time

def create_spark_session(app_name="PySpark Analytics", cores=4, memory="4g"):
    """Create and configure a Spark session"""
    return SparkSession.builder \
        .appName(app_name) \
        .master(f"local[{cores}]") \
        .config("spark.driver.memory", memory) \
        .config("spark.executor.memory", memory) \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()

def generate_large_dataset(spark, num_records=10_000_000):
    """
    Generate a large synthetic dataset for analytics
    num_records: Number of records to generate (default 10M for demonstration)
    """
    print(f"\n{'='*60}")
    print(f"Generating {num_records:,} synthetic records...")
    print(f"{'='*60}")
    
    # Define schema
    schema = StructType([
        StructField("user_id", IntegerType(), True),
        StructField("product_id", IntegerType(), True),
        StructField("category", StringType(), True),
        StructField("purchase_amount", DoubleType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("region", StringType(), True),
        StructField("timestamp", TimestampType(), True),
    ])
    
    # Generate sample data
    categories = ["Electronics", "Clothing", "Food", "Books", "Home", "Sports"]
    regions = ["North America", "Europe", "Asia", "South America", "Africa"]
    
    def generate_record(idx):
        base_date = datetime(2023, 1, 1)
        return (
            random.randint(1, 100000),  # user_id
            random.randint(1, 50000),   # product_id
            random.choice(categories),  # category
            round(random.uniform(10, 1000), 2),  # purchase_amount
            random.randint(1, 100),     # quantity
            random.choice(regions),     # region
            base_date + timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
        )
    
    # Create RDD and convert to DataFrame
    data_rdd = spark.sparkContext.parallelize(range(num_records), numPartitions=100)
    df = data_rdd.map(generate_record).toDF(schema=schema)
    
    # Cache the dataframe for repeated use
    df.cache()
    df.count()  # Trigger caching
    
    print(f"✓ Generated {num_records:,} records")
    return df

def analyze_sales_metrics(df):
    """Perform comprehensive sales metrics analysis"""
    print(f"\n{'='*60}")
    print("SALES METRICS ANALYSIS")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Total sales statistics
    metrics = df.agg(
        spark_sum("purchase_amount").alias("total_sales"),
        avg("purchase_amount").alias("avg_sale_amount"),
        spark_max("purchase_amount").alias("max_sale_amount"),
        spark_min("purchase_amount").alias("min_sale_amount"),
        stddev("purchase_amount").alias("stddev_sale_amount"),
        count("*").alias("total_transactions")
    ).collect()[0]
    
    print(f"\nTotal Sales: ${metrics['total_sales']:,.2f}")
    print(f"Average Sale Amount: ${metrics['avg_sale_amount']:,.2f}")
    print(f"Max Sale Amount: ${metrics['max_sale_amount']:,.2f}")
    print(f"Min Sale Amount: ${metrics['min_sale_amount']:,.2f}")
    print(f"Std Dev: ${metrics['stddev_sale_amount']:,.2f}")
    print(f"Total Transactions: {metrics['total_transactions']:,}")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Completed in {elapsed:.2f} seconds")
    
    return metrics

def analyze_by_category(df):
    """Analyze sales performance by product category"""
    print(f"\n{'='*60}")
    print("SALES BY CATEGORY")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    category_analysis = df.groupBy("category").agg(
        spark_sum("purchase_amount").alias("total_sales"),
        avg("purchase_amount").alias("avg_sale_amount"),
        count("*").alias("num_transactions"),
        spark_sum("quantity").alias("total_quantity")
    ).orderBy(col("total_sales").desc())
    
    print("\nCategory Performance:")
    print("-" * 80)
    for row in category_analysis.collect():
        print(f"{row['category']:15} | Sales: ${row['total_sales']:>12,.2f} | "
              f"Avg: ${row['avg_sale_amount']:>8,.2f} | "
              f"Transactions: {row['num_transactions']:>8,} | "
              f"Qty: {row['total_quantity']:>8,}")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Completed in {elapsed:.2f} seconds")

def analyze_by_region(df):
    """Analyze sales performance by geographic region"""
    print(f"\n{'='*60}")
    print("SALES BY REGION")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    region_analysis = df.groupBy("region").agg(
        spark_sum("purchase_amount").alias("total_sales"),
        avg("purchase_amount").alias("avg_sale_amount"),
        count("*").alias("num_transactions"),
        percentile_approx("purchase_amount", 0.5).alias("median_sale")
    ).orderBy(col("total_sales").desc())
    
    print("\nRegional Performance:")
    print("-" * 80)
    for row in region_analysis.collect():
        print(f"{row['region']:20} | Sales: ${row['total_sales']:>12,.2f} | "
              f"Avg: ${row['avg_sale_amount']:>8,.2f} | "
              f"Transactions: {row['num_transactions']:>8,} | "
              f"Median: ${row['median_sale']:>8,.2f}")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Completed in {elapsed:.2f} seconds")

def analyze_user_segmentation(df):
    """Segment users by purchase behavior"""
    print(f"\n{'='*60}")
    print("USER SEGMENTATION ANALYSIS")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Calculate user-level metrics
    user_metrics = df.groupBy("user_id").agg(
        spark_sum("purchase_amount").alias("total_spending"),
        count("*").alias("num_purchases"),
        avg("purchase_amount").alias("avg_purchase")
    )
    
    # Segment users
    user_segments = user_metrics.withColumn(
        "segment",
        when(col("total_spending") > 5000, "VIP")
        .when(col("total_spending") > 1000, "Premium")
        .when(col("total_spending") > 100, "Regular")
        .otherwise("Casual")
    )
    
    # Analyze segments
    segment_stats = user_segments.groupBy("segment").agg(
        count("*").alias("num_users"),
        spark_sum("total_spending").alias("total_segment_spending"),
        avg("num_purchases").alias("avg_purchases_per_user"),
        avg("total_spending").alias("avg_spending_per_user")
    ).orderBy(col("total_segment_spending").desc())
    
    print("\nUser Segments:")
    print("-" * 80)
    for row in segment_stats.collect():
        print(f"{row['segment']:10} | Users: {row['num_users']:>8,} | "
              f"Total Spending: ${row['total_segment_spending']:>12,.2f} | "
              f"Avg per User: ${row['avg_spending_per_user']:>10,.2f} | "
              f"Avg Purchases: {row['avg_purchases_per_user']:>6.1f}")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Completed in {elapsed:.2f} seconds")

def analyze_temporal_trends(df):
    """Analyze sales trends over time"""
    print(f"\n{'='*60}")
    print("TEMPORAL TRENDS ANALYSIS")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Extract date components
    temporal_df = df.withColumn("year", year(col("timestamp"))) \
                     .withColumn("month", month(col("timestamp"))) \
                     .withColumn("day", dayofmonth(col("timestamp")))
    
    # Monthly trends
    monthly_trends = temporal_df.groupBy("year", "month").agg(
        spark_sum("purchase_amount").alias("monthly_sales"),
        count("*").alias("num_transactions"),
        avg("purchase_amount").alias("avg_sale")
    ).orderBy("year", "month")
    
    print("\nMonthly Sales Trends (Sample):")
    print("-" * 80)
    for i, row in enumerate(monthly_trends.collect()[:12]):
        print(f"Year: {row['year']} | Month: {row['month']:2d} | "
              f"Sales: ${row['monthly_sales']:>12,.2f} | "
              f"Transactions: {row['num_transactions']:>8,} | "
              f"Avg: ${row['avg_sale']:>8,.2f}")
        if i >= 11:  # Show first 12 months
            break
    
    elapsed = time.time() - start_time
    print(f"\n✓ Completed in {elapsed:.2f} seconds")

def analyze_product_performance(df):
    """Analyze top-performing products"""
    print(f"\n{'='*60}")
    print("TOP PRODUCTS ANALYSIS")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    product_analysis = df.groupBy("product_id").agg(
        spark_sum("purchase_amount").alias("total_sales"),
        count("*").alias("num_sales"),
        avg("purchase_amount").alias("avg_price"),
        spark_sum("quantity").alias("total_quantity")
    ).orderBy(col("total_sales").desc()).limit(10)
    
    print("\nTop 10 Products by Sales:")
    print("-" * 80)
    print(f"{'Product ID':>12} | {'Total Sales':>12} | {'Sales Count':>10} | "
          f"{'Avg Price':>10} | {'Qty Sold':>10}")
    print("-" * 80)
    for row in product_analysis.collect():
        print(f"{row['product_id']:>12} | ${row['total_sales']:>11,.2f} | "
              f"{row['num_sales']:>10,} | ${row['avg_price']:>9,.2f} | "
              f"{row['total_quantity']:>10,}")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Completed in {elapsed:.2f} seconds")

def show_dataframe_info(df):
    """Display basic dataframe information"""
    print(f"\n{'='*60}")
    print("DATAFRAME INFORMATION")
    print(f"{'='*60}")
    
    print(f"\nTotal Records: {df.count():,}")
    print(f"Number of Partitions: {df.rdd.getNumPartitions()}")
    print(f"\nSchema:")
    df.printSchema()
    
    print(f"\nSample Data (First 5 rows):")
    df.show(5)

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("PySpark LARGE-SCALE DATA ANALYTICS DEMONSTRATION")
    print("="*60)
    
    # Create Spark session
    spark = create_spark_session(cores=4, memory="4g")
    
    # Generate large dataset
    df = generate_large_dataset(spark, num_records=10_000_000)
    
    # Display dataframe info
    show_dataframe_info(df)
    
    # Run comprehensive analyses
    total_start = time.time()
    
    analyze_sales_metrics(df)
    analyze_by_category(df)
    analyze_by_region(df)
    analyze_user_segmentation(df)
    analyze_temporal_trends(df)
    analyze_product_performance(df)
    
    total_elapsed = time.time() - total_start
    
    # Summary
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Total Execution Time: {total_elapsed:.2f} seconds")
    print(f"Records Processed: 10,000,000")
    print(f"Processing Rate: {10_000_000 / total_elapsed:,.0f} records/second")
    
    # Stop Spark session
    spark.stop()
    print("\n✓ Spark session closed successfully")

if __name__ == "__main__":
    main()
