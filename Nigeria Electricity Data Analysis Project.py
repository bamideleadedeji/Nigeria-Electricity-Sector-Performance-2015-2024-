#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Data manipulation and analysis
import pandas as pd
import numpy as np

# Data visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Statistical analysis
from scipy import stats

# Date handling
from datetime import datetime

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)

print("All libraries imported successfully!")


# In[18]:


pip install openpyxl


# In[4]:


# Load Data
import os
import pandas as pd

downloads_path = r'C:\Users\user\Downloads'
file_name = 'Nigeria Electricity Data.csv'

full_file_path = os.path.join(downloads_path, file_name)

df = pd.read_csv(full_file_path)


# In[5]:


print("\nDataset shape:", df.shape)
print("\nFirst 10 rows:")
display(df.head(10))

print("\nColumn names:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")


# In[6]:


print("TRANSFORMING DATA FROM WIDE TO LONG FORMAT")
print("=" * 50)

# Identify the month columns (they start from column index 3)
month_columns = df.columns[3:]

print(f"Found {len(month_columns)} month columns")
print("Month columns:", month_columns.tolist())

# Melt the dataframe to convert months from columns to rows
df_long = pd.melt(df, 
                  id_vars=['Disco', 'Indicator', 'Units'],
                  value_vars=month_columns,
                  var_name='Month',
                  value_name='Value')

print(f"Original shape: {df.shape}")
print(f"Transformed shape: {df_long.shape}")
print("\nFirst 10 rows of transformed data:")
display(df_long.head(10))


# In[7]:


print("DATA CLEANING AND VALIDATION")
print("=" * 40)

# Create a clean copy
df_clean = df_long.copy()

print("1. Checking for missing values...")
missing_before = df_clean['Value'].isnull().sum()
print(f"   Missing values before cleaning: {missing_before}")

# Remove rows with missing values
df_clean = df_clean.dropna(subset=['Value'])
print(f"   Removed {missing_before} rows with missing values")

print("2. Checking data types...")
print(f"   Value column type: {df_clean['Value'].dtype}")

# Convert Month to proper datetime
print("3. Converting Month column to datetime...")
df_clean['Month'] = pd.to_datetime(df_clean['Month'], format='%b %Y')
df_clean['Year'] = df_clean['Month'].dt.year
df_clean['Month_Num'] = df_clean['Month'].dt.month
df_clean['Month_Name'] = df_clean['Month'].dt.month_name()

print("4. Checking unique values in each column:")
print(f"Number of Discos: {len(df_clean['Disco'].unique())}")
print(f"Discos: {df_clean['Disco'].unique()}")
print(f"Indicators: {df_clean['Indicator'].unique()}")
print(f"Time period: {df_clean['Month'].min().strftime('%B %Y')} to {df_clean['Month'].max().strftime('%B %Y')}")
print(f"Years: {sorted(df_clean['Year'].unique())}")

print(f"\nFinal cleaned dataset shape: {df_clean.shape}")
print(f"Total records: {len(df_clean):,}")


# In[8]:


print("EXPLORING TRANSFORMED DATA")
print("=" * 35)

print("First 15 rows of cleaned data:")
display(df_clean.head(15))

print("\nBasic statistics for numerical values:")
print(df_clean['Value'].describe())

print("\nNumber of records per Disco:")
disco_counts = df_clean['Disco'].value_counts()
print(disco_counts)

print("\nNumber of records per Indicator:")
indicator_counts = df_clean['Indicator'].value_counts()
print(indicator_counts)

print(f"\nData covers {len(df_clean['Year'].unique())} years: {sorted(df_clean['Year'].unique())}")


# In[9]:


print("CREATING SEPARATE DATAFRAMES FOR ANALYSIS")
print("=" * 45)

# Get unique indicators
indicators = df_clean['Indicator'].unique()
print("Available indicators:")
for i, indicator in enumerate(indicators, 1):
    print(f"{i}. {indicator}")

# Create separate dataframes for key indicators
customer_data = df_clean[df_clean['Indicator'] == 'TOTAL CUSTOMER NUMBER'].copy()
metered_data = df_clean[df_clean['Indicator'] == 'NUMBER OF METERED CUSTOMERS'].copy()
estimated_data = df_clean[df_clean['Indicator'] == 'NUMBER OF ESTIMATED CUSTOMERS'].copy()
revenue_data = df_clean[df_clean['Indicator'] == 'REVENUE COLLECTED'].copy()
energy_data = df_clean[df_clean['Indicator'] == 'ENERGY BILLED/ELECTRICITY SUPPLY'].copy()

print(f"\nDataFrame sizes:")
print(f"Total Customer Data: {customer_data.shape}")
print(f"Metered Customers: {metered_data.shape}")
print(f"Estimated Customers: {estimated_data.shape}")
print(f"Revenue Data: {revenue_data.shape}")
print(f"Energy Data: {energy_data.shape}")


# In[11]:


import matplotlib.pyplot as plt

print("OVERALL GROWTH ANALYSIS - TOTAL CUSTOMERS")
print("=" * 50)

if not customer_data.empty:
    # Calculate total customers over time
    total_customers_trend = customer_data.groupby('Month')['Value'].sum()
    
    plt.figure(figsize=(14, 8))
    
    # Plot total customers
    plt.subplot(2, 2, 1)
    plt.plot(total_customers_trend.index, total_customers_trend.values, 
             color='blue', linewidth=2, marker='o', markersize=3)
    plt.title('Total Customers Nationwide', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Number of Customers (Millions)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Plot growth rate
    plt.subplot(2, 2, 2)
    growth_rate = total_customers_trend.pct_change() * 100
    plt.plot(growth_rate.index, growth_rate.values, 
             color='green', linewidth=2, marker='s', markersize=3)
    plt.title('Monthly Growth Rate (%)', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Growth Rate (%)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Customer distribution by Disco (latest)
    plt.subplot(2, 2, 3)
    latest_customers = customer_data[customer_data['Month'] == customer_data['Month'].max()]
    latest_customers_sorted = latest_customers.sort_values('Value', ascending=True)
    
    plt.barh(latest_customers_sorted['Disco'], latest_customers_sorted['Value'], 
             color='lightblue')
    plt.title(f'Customer Distribution by Disco\n({latest_customers_sorted["Month"].iloc[0].strftime("%B %Y")})', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Number of Customers')
    plt.tight_layout()
    
    # Yearly growth
    plt.subplot(2, 2, 4)
    yearly_customers = customer_data.groupby('Year')['Value'].sum()
    yearly_growth = yearly_customers.pct_change() * 100
    
    plt.bar(yearly_growth.index, yearly_growth.values, color='orange', alpha=0.7)
    plt.title('Yearly Customer Growth Rate (%)', fontsize=14, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Growth Rate (%)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print key statistics
    print(f"\nKEY CUSTOMER STATISTICS:")
    print(f"Starting customers (Jan 2015): {total_customers_trend.iloc[0]:,.0f}")
    print(f"Latest customers (Jun 2024): {total_customers_trend.iloc[-1]:,.0f}")
    print(f"Total growth: {total_customers_trend.iloc[-1] - total_customers_trend.iloc[0]:,.0f} customers")
    print(f"Percentage growth: {((total_customers_trend.iloc[-1] - total_customers_trend.iloc[0]) / total_customers_trend.iloc[0] * 100):.1f}%")
    print(f"Average monthly growth rate: {growth_rate.mean():.2f}%")
    
    print(f"\nTop 5 Discos by Customer Base (Latest):")
    display(latest_customers.nlargest(5, 'Value')[['Disco', 'Value']])
    
else:
    print("No customer data available")


# In[12]:


print("REVENUE ANALYSIS - DEEP INSIGHTS")
print("=" * 45)

if not revenue_data.empty:
    # Calculate total revenue over time
    total_revenue_trend = revenue_data.groupby('Month')['Value'].sum()
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Total revenue trend
    plt.subplot(2, 3, 1)
    plt.plot(total_revenue_trend.index, total_revenue_trend.values / 1000,  # Convert to billions
             color='red', linewidth=2, marker='o', markersize=3)
    plt.title('Total Monthly Revenue', fontsize=12, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Revenue (Billion Naira)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Plot 2: Revenue by Disco (latest month)
    plt.subplot(2, 3, 2)
    latest_revenue = revenue_data[revenue_data['Month'] == revenue_data['Month'].max()]
    latest_revenue_sorted = latest_revenue.sort_values('Value', ascending=True)
    
    plt.barh(latest_revenue_sorted['Disco'], latest_revenue_sorted['Value'] / 1000,  # Convert to billions
             color='lightcoral')
    plt.title(f'Revenue by Disco (Billion Naira)\n{latest_revenue_sorted["Month"].iloc[0].strftime("%B %Y")}', 
              fontsize=12, fontweight='bold')
    plt.xlabel('Revenue (Billion Naira)')
    
    # Plot 3: Yearly revenue totals
    plt.subplot(2, 3, 3)
    yearly_revenue = revenue_data.groupby('Year')['Value'].sum() / 1000  # Convert to billions
    plt.bar(yearly_revenue.index, yearly_revenue.values, color='red', alpha=0.7)
    plt.title('Annual Revenue (Billion Naira)', fontsize=12, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Revenue (Billion Naira)')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Revenue growth rate
    plt.subplot(2, 3, 4)
    revenue_growth = total_revenue_trend.pct_change() * 100
    plt.plot(revenue_growth.index, revenue_growth.values, 
             color='purple', linewidth=2, marker='s', markersize=3)
    plt.title('Monthly Revenue Growth Rate (%)', fontsize=12, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Growth Rate (%)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Plot 5: Seasonal revenue pattern
    plt.subplot(2, 3, 5)
    seasonal_revenue = revenue_data.groupby('Month_Num')['Value'].mean() / 1000  # Convert to billions
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    plt.plot(months, seasonal_revenue.values, marker='o', color='darkred', linewidth=2)
    plt.title('Average Monthly Revenue Pattern', fontsize=12, fontweight='bold')
    plt.xlabel('Month')
    plt.ylabel('Average Revenue (Billion Naira)')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Cumulative revenue
    plt.subplot(2, 3, 6)
    cumulative_revenue = total_revenue_trend.cumsum() / 1000  # Convert to billions
    plt.plot(cumulative_revenue.index, cumulative_revenue.values, 
             color='brown', linewidth=2)
    plt.title('Cumulative Revenue Over Time', fontsize=12, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Revenue (Billion Naira)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Key revenue statistics
    print(f"\nKEY REVENUE STATISTICS:")
    print(f"Starting monthly revenue (Jan 2015): ₦{total_revenue_trend.iloc[0]:,.2f} million")
    print(f"Latest monthly revenue (Jun 2024): ₦{total_revenue_trend.iloc[-1]:,.2f} million")
    print(f"Total revenue collected (all time): ₦{total_revenue_trend.sum():,.2f} million")
    print(f"Average monthly growth rate: {revenue_growth.mean():.2f}%")
    print(f"Highest revenue month: ₦{total_revenue_trend.max():,.2f} million")
    print(f"Peak revenue season: {months[seasonal_revenue.idxmax() - 1]}")
    
    print(f"\nTop 5 Revenue Generating Discos (Latest):")
    display(latest_revenue.nlargest(5, 'Value')[['Disco', 'Value']])
    
else:
    print("No revenue data available")


# In[13]:


print("COMPREHENSIVE METERING ANALYSIS")
print("=" * 45)

if not metered_data.empty and not estimated_data.empty:
    # Get the latest data
    latest_date = df_clean['Month'].max()
    latest_metered = metered_data[metered_data['Month'] == latest_date]
    latest_estimated = estimated_data[estimated_data['Month'] == latest_date]
    latest_customers = customer_data[customer_data['Month'] == latest_date]
    
    # Merge data for analysis
    metering_analysis = pd.merge(
        latest_customers[['Disco', 'Value']].rename(columns={'Value': 'Total_Customers'}),
        latest_metered[['Disco', 'Value']].rename(columns={'Value': 'Metered_Customers'}),
        on='Disco'
    )
    metering_analysis = pd.merge(
        metering_analysis,
        latest_estimated[['Disco', 'Value']].rename(columns={'Value': 'Estimated_Customers'}),
        on='Disco'
    )
    
    # Calculate metrics
    metering_analysis['Metered_Percentage'] = (metering_analysis['Metered_Customers'] / metering_analysis['Total_Customers']) * 100
    metering_analysis['Estimated_Percentage'] = (metering_analysis['Estimated_Customers'] / metering_analysis['Total_Customers']) * 100
    
    # National metering rate over time
    national_metering = pd.merge(
        customer_data.groupby('Month')['Value'].sum().rename('Total_Customers'),
        metered_data.groupby('Month')['Value'].sum().rename('Metered_Customers'),
        on='Month'
    )
    national_metering['National_Metering_Rate'] = (national_metering['Metered_Customers'] / national_metering['Total_Customers']) * 100
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: National metering rate trend
    plt.subplot(2, 3, 1)
    plt.plot(national_metering.index, national_metering['National_Metering_Rate'], 
             color='green', linewidth=2, marker='o', markersize=3)
    plt.title('National Metering Rate Over Time', fontsize=12, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Metering Rate (%)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Plot 2: Current metering rates by Disco
    plt.subplot(2, 3, 2)
    metering_sorted = metering_analysis.sort_values('Metered_Percentage', ascending=True)
    plt.barh(metering_sorted['Disco'], metering_sorted['Metered_Percentage'], color='lightgreen')
    plt.title(f'Metering Rates by Disco\n({latest_date.strftime("%B %Y")})', fontsize=12, fontweight='bold')
    plt.xlabel('Metered Customers (%)')
    plt.axvline(x=50, color='red', linestyle='--', alpha=0.7, label='50% Target')
    plt.legend()
    
    # Plot 3: Metered vs Estimated distribution
    plt.subplot(2, 3, 3)
    categories = ['Metered', 'Estimated']
    values = [metering_analysis['Metered_Customers'].sum(), metering_analysis['Estimated_Customers'].sum()]
    colors = ['green', 'orange']
    plt.pie(values, labels=categories, autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('National Customer Distribution\n(Metered vs Estimated)', fontsize=12, fontweight='bold')
    
    # Plot 4: Metering progress comparison (first vs last year)
    first_year = df_clean['Year'].min()
    last_year = df_clean['Year'].max()
    
    first_year_metering = metered_data[metered_data['Year'] == first_year].groupby('Disco')['Value'].mean()
    last_year_metering = metered_data[metered_data['Year'] == last_year].groupby('Disco')['Value'].mean()
    
    progress_data = pd.DataFrame({
        'First_Year': first_year_metering,
        'Last_Year': last_year_metering
    }).dropna()
    
    progress_data['Growth'] = ((progress_data['Last_Year'] - progress_data['First_Year']) / progress_data['First_Year']) * 100
    
    plt.subplot(2, 3, 4)
    plt.barh(progress_data.index, progress_data['Growth'], color='blue', alpha=0.7)
    plt.title(f'Metered Customer Growth ({first_year} to {last_year})', fontsize=12, fontweight='bold')
    plt.xlabel('Growth Rate (%)')
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Top and bottom performers
    plt.subplot(2, 3, 5)
    top_5 = metering_analysis.nlargest(5, 'Metered_Percentage')
    bottom_5 = metering_analysis.nsmallest(5, 'Metered_Percentage')
    
    comparison_df = pd.concat([top_5, bottom_5])
    plt.barh(comparison_df['Disco'], comparison_df['Metered_Percentage'], 
             color=['green']*5 + ['red']*5)
    plt.title('Top 5 vs Bottom 5 Metering Rates', fontsize=12, fontweight='bold')
    plt.xlabel('Metering Rate (%)')
    
    plt.tight_layout()
    plt.show()
    
    # Key metering statistics
    print(f"\nKEY METERING STATISTICS:")
    current_rate = national_metering['National_Metering_Rate'].iloc[-1]
    starting_rate = national_metering['National_Metering_Rate'].iloc[0]
    print(f"Current national metering rate: {current_rate:.1f}%")
    print(f"Starting metering rate (2015): {starting_rate:.1f}%")
    print(f"Improvement: {current_rate - starting_rate:.1f} percentage points")
    print(f"Total metered customers: {metering_analysis['Metered_Customers'].sum():,.0f}")
    print(f"Total estimated customers: {metering_analysis['Estimated_Customers'].sum():,.0f}")
    
    print(f"\nBest Performing Discos (Metering Rate):")
    display(metering_analysis.nlargest(5, 'Metered_Percentage')[['Disco', 'Metered_Percentage']])
    
    print(f"\nDiscos Needing Improvement:")
    display(metering_analysis.nsmallest(5, 'Metered_Percentage')[['Disco', 'Metered_Percentage']])
    
else:
    print("Required data not available for metering analysis")


# In[14]:


print("ENERGY SUPPLY ANALYSIS")
print("=" * 30)

if not energy_data.empty:
    # Calculate total energy supply
    total_energy_trend = energy_data.groupby('Month')['Value'].sum()
    
    plt.figure(figsize=(15, 8))
    
    # Plot 1: Total energy supply trend
    plt.subplot(2, 3, 1)
    plt.plot(total_energy_trend.index, total_energy_trend.values, 
             color='orange', linewidth=2, marker='o', markersize=3)
    plt.title('Total Energy Supplied (GWh)', fontsize=12, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Energy (GWh)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Plot 2: Energy by Disco (latest)
    plt.subplot(2, 3, 2)
    latest_energy = energy_data[energy_data['Month'] == energy_data['Month'].max()]
    latest_energy_sorted = latest_energy.sort_values('Value', ascending=True)
    
    plt.barh(latest_energy_sorted['Disco'], latest_energy_sorted['Value'], color='gold')
    plt.title(f'Energy Supply by Disco (GWh)\n{latest_energy_sorted["Month"].iloc[0].strftime("%B %Y")}', 
              fontsize=12, fontweight='bold')
    plt.xlabel('Energy (GWh)')
    
    # Plot 3: Seasonal pattern
    plt.subplot(2, 3, 3)
    seasonal_energy = energy_data.groupby('Month_Num')['Value'].mean()
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    plt.plot(months, seasonal_energy.values, marker='o', color='darkorange', linewidth=2)
    plt.title('Average Monthly Energy Pattern', fontsize=12, fontweight='bold')
    plt.xlabel('Month')
    plt.ylabel('Average Energy (GWh)')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Yearly totals
    plt.subplot(2, 3, 4)
    yearly_energy = energy_data.groupby('Year')['Value'].sum()
    plt.bar(yearly_energy.index, yearly_energy.values, color='orange', alpha=0.7)
    plt.title('Annual Energy Supply (GWh)', fontsize=12, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Energy (GWh)')
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Energy growth rate
    plt.subplot(2, 3, 5)
    energy_growth = total_energy_trend.pct_change() * 100
    plt.plot(energy_growth.index, energy_growth.values, 
             color='brown', linewidth=2, marker='s', markersize=3)
    plt.title('Monthly Energy Growth Rate (%)', fontsize=12, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Growth Rate (%)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Key energy statistics
    print(f"\nKEY ENERGY STATISTICS:")
    print(f"Starting monthly supply (Jan 2015): {total_energy_trend.iloc[0]:,.0f} GWh")
    print(f"Latest monthly supply (Jun 2024): {total_energy_trend.iloc[-1]:,.0f} GWh")
    print(f"Total energy supplied (all time): {total_energy_trend.sum():,.0f} GWh")
    print(f"Average monthly growth rate: {energy_growth.mean():.2f}%")
    print(f"Peak energy month: {total_energy_trend.max():,.0f} GWh")
    print(f"Peak energy season: {months[seasonal_energy.idxmax() - 1]}")
    
    print(f"\nTop 5 Energy Supplying Discos (Latest):")
    display(latest_energy.nlargest(5, 'Value')[['Disco', 'Value']])
    
else:
    print("No energy data available")


# In[15]:


print("COMPARATIVE ANALYSIS - LATEST PERFORMANCE")
print("=" * 50)

latest_date = df_clean['Month'].max()
print(f"Analysis as of: {latest_date.strftime('%B %Y')}")

# Get latest data for all indicators
latest_data = df_clean[df_clean['Month'] == latest_date]

# Create a comprehensive summary
summary_data = []

for disco in latest_data['Disco'].unique():
    disco_data = latest_data[latest_data['Disco'] == disco]
    
    summary = {'Disco': disco}
    for indicator in indicators:
        value = disco_data[disco_data['Indicator'] == indicator]['Value']
        if not value.empty:
            summary[indicator] = value.values[0]
        else:
            summary[indicator] = np.nan
    
    summary_data.append(summary)

summary_df = pd.DataFrame(summary_data)

print("\nLatest Performance Summary:")
display(summary_df.head(10))

# Calculate key metrics
if all(col in summary_df.columns for col in ['TOTAL CUSTOMER NUMBER', 'NUMBER OF METERED CUSTOMERS', 'REVENUE COLLECTED']):
    summary_df['Metering_Rate'] = (summary_df['NUMBER OF METERED CUSTOMERS'] / summary_df['TOTAL CUSTOMER NUMBER']) * 100
    summary_df['Revenue_Per_Customer'] = summary_df['REVENUE COLLECTED'] / summary_df['TOTAL CUSTOMER NUMBER']
    
    print("\nKey Performance Indicators:")
    kpi_df = summary_df[['Disco', 'TOTAL CUSTOMER NUMBER', 'Metering_Rate', 'Revenue_Per_Customer']].copy()
    kpi_df = kpi_df.sort_values('TOTAL CUSTOMER NUMBER', ascending=False)
    display(kpi_df)


# In[16]:


print("EXPORTING ANALYSIS RESULTS")
print("=" * 35)

# Export the transformed data
df_clean.to_csv('nigeria_electricity_transformed_data.csv', index=False)
print("Transformed data saved as 'nigeria_electricity_transformed_data.csv'")

# Export summary statistics
if 'summary_df' in locals():
    summary_df.to_csv('disco_performance_summary.csv', index=False)
    print("Disco performance summary saved")

# Export time series data for key indicators
key_indicators = ['TOTAL CUSTOMER NUMBER', 'REVENUE COLLECTED', 'ENERGY BILLED/ELECTRICITY SUPPLY']
for indicator in key_indicators:
    indicator_data = df_clean[df_clean['Indicator'] == indicator]
    if not indicator_data.empty:
        filename = f"{indicator.lower().replace(' ', '_').replace('/', '_')}.csv"
        indicator_data.to_csv(filename, index=False)
        print(f"{indicator} data saved as '{filename}'")

print("\n" + "="*60)
print("ANALYSIS COMPLETED SUCCESSFULLY!")
print("="*60)

print(f"""
ANALYSIS SUMMARY:

Dataset Overview:
• Original shape: {df.shape}
• Transformed shape: {df_clean.shape}
• Time period: {df_clean['Month'].min().strftime('%B %Y')} to {df_clean['Month'].max().strftime('%B %Y')}
• Number of Discos: {len(df_clean['Disco'].unique())}
• Key indicators analyzed: {len(indicators)}

Key Insights Generated:
1. Customer growth trends over time
2. Revenue collection patterns
3. Metering rates across Discos
4. Energy supply trends
5. Comparative performance analysis

Files Generated:
• nigeria_electricity_transformed_data.csv - Complete transformed dataset
• Individual indicator CSV files
• Performance summary files

Next Steps:
• Create interactive dashboards
• Perform predictive modeling
• Analyze seasonal patterns in depth
• Compare Disco performance metrics
""")


# In[ ]:




