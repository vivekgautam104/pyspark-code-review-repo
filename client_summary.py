import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import *
from pyspark.sql.functions import to_date, date_format

# Initialize Glue context
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

# Set the configuration
spark.conf.set("spark.sql.legacy.parquet.nanosAsLong", "true")
spark.conf.set("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")

job = Job(glueContext)

# Read the source tables and handle timestamp conversion
# First, read as regular parquet
clients_df = spark.read.parquet("s3://account-us-east-1-financial-data/clients/").repartition("client_id")
positions_df = spark.read.parquet("s3://account-us-east-1-financial-data/positions/").repartition("client_id")

# Print schemas to debug
print("Clients Schema:")
clients_df.printSchema()
print("Positions Schema:")
positions_df.printSchema()

# Convert epoch timestamps to dates
# Assuming timestamps are in seconds. If in milliseconds, divide by 1000
clients_df = clients_df.withColumn("inception_date", 
    F.to_date(F.from_unixtime(F.col("inception_date"))))
positions_df = positions_df.withColumn("date", 
    F.to_date(F.from_unixtime(F.col("date"))))

# Rest of your transformations remain the same
combined_df = positions_df.join(
    F.broadcast(clients_df),
    on="client_id",
    how="left"
)

# Add transformed columns
final_df = combined_df.withColumn(
    "roi", 
    (F.col("market_value") - F.col("cost_basis")) / F.col("cost_basis")
).withColumn(
    "days_since_inception",
    F.datediff(F.col("date"), F.col("inception_date"))
).withColumn(
    "position_rank", 
    F.row_number().over(
        Window.partitionBy("client_id", "date")
        .orderBy(F.desc("market_value"))
    )
).cache()

# Calculate aggregations
client_summary = final_df.groupBy("client_id", "date").agg(
    F.sum("market_value").alias("total_portfolio_value"),
    F.count("ticker").alias("number_of_positions"),
    F.avg("roi").alias("average_roi")
)

# Join the summary back
enriched_df = final_df.join(
    client_summary,
    on=["client_id", "date"],
    how="left"
)

# Select final columns
output_df = enriched_df.select(
    "date",
    "client_id",
    "name",
    "risk_profile",
    "client_type",
    "relationship_manager",
    "ticker",
    "quantity",
    "price",
    "market_value",
    "cost_basis",
    "unrealized_gain_loss",
    "sector",
    "market_cap",
    "region",
    "roi",
    "days_since_inception",
    "position_rank",
    "total_portfolio_value",
    "number_of_positions",
    "average_roi"
)

# Convert date columns to string format before writing
output_df = output_df.withColumn("date", date_format(to_date("date"), "yyyy-MM-dd"))
# output_df = output_df.withColumn("inception_date", date_format(to_date("inception_date"), "yyyy-MM-dd"))

output_df.createOrReplaceTempView("client_summary_view")

s3_target_path = "s3://433867424185-us-east-1-financial-data/client_summary/"
target_glue_db_name = "financedb"
target_glue_table_name = "client_summary"

spark.sql(f"USE {target_glue_db_name}")
spark.sql(f"DROP TABLE IF EXISTS {target_glue_table_name}")
spark.sql(
    f"""
    CREATE TABLE {target_glue_table_name}
    LOCATION '{s3_target_path}'
    AS 
    SELECT 
        date,
        client_id,
        name,
        risk_profile,
        client_type,
        relationship_manager,
        ticker,
        quantity,
        price,
        market_value,
        cost_basis,
        unrealized_gain_loss,
        sector,
        market_cap,
        region,
        roi,
        days_since_inception,
        position_rank,
        total_portfolio_value,
        number_of_positions,
        average_roi
    FROM client_summary_view
    """)

# # Write output
# output_df.write.mode("overwrite").parquet(
#     "s3://433867424185-us-east-1-financial-data/client_summary/"
# )



job.commit()
