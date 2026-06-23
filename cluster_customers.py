import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 1. Load data
df = pd.read_csv('customers.csv')

# 2. Clustering-ku unga feature-ah eduthu kolga (Annual Income & Spending Score)
# Ipo namma easy-ah puriyarathuku intha rendu features edukkirom
X = df[['Annual_Income_k', 'Spending_Score']]

# 3. Apply K-Means Clustering (Let's make 4 groups)
kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# 4. Plot the Clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df, 
    x='Annual_Income_k', 
    y='Spending_Score', 
    hue='Cluster', 
    palette='viridis', 
    s=100
)

# Plot the center points (Centroids) of each group
plt.scatter(
    kmeans.cluster_centers_[:, 0], 
    kmeans.cluster_centers_[:, 1], 
    s=300, 
    c='red', 
    marker='X', 
    label='Centroids'
)

plt.title('Customer Segments using K-Means Clustering')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

# Save and Show
plt.savefig('customer_clusters.png')
print("🔥 Clustering done! Image saved as 'customer_clusters.png'")
plt.show()