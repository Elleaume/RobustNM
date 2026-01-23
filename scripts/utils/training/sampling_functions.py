import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

def sample_age(df, n, seed):
    np.random.seed(seed)  # Set the seed for numpy random number generator

    n_bins = 10  # Fixed number of bins
    
    # Discretize the age variable into bins
    age_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile', subsample=None)
    age_bins = age_discretizer.fit_transform(df[['age']])
    
    sampled_df = pd.DataFrame()
    
    total_samples = n
    total_samples_per_sex = n // 2
    extra_sample = n % 2  # 1 if n is odd, 0 otherwise
    
    base_samples_per_bin = total_samples_per_sex // n_bins
    extra_samples = total_samples_per_sex % n_bins  # Extra samples to distribute

    # Randomly decide where to add extra samples for each sex
    extra_samples_bins_male = np.random.choice(n_bins, extra_samples, replace=False)
    extra_samples_bins_female = np.random.choice(n_bins, extra_samples, replace=False)

    # Decide randomly which sex gets the extra sample if n is odd
    if extra_sample == 1:
        sex_for_extra_sample = np.random.choice([1, 2])
        random_bin = np.random.choice(n_bins)
    
    for sex in [1, 2]:  # Assuming 1 is male and 2 is female
        for i in range(n_bins):
            # Determine number of samples for this bin
            n_samples = base_samples_per_bin + (1 if (i in extra_samples_bins_male and sex == 1) or (i in extra_samples_bins_female and sex == 2) else 0)
            
            # If n is odd, assign the extra sample to one of the sexes
            if extra_sample == 1 and sex == sex_for_extra_sample and i == random_bin:  # Add to a random bin 
                n_samples += 1
                
            # Fetch indices for current bin and sex
            bin_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]
            
            # Sample without replacement
            sampled_indices = np.random.choice(bin_indices, n_samples, replace=True) if n_samples > 0 else []
            
            # Concatenate the samples
            if n_samples > 0:  # Check to avoid empty selections
                sampled_df_bin = df.iloc[sampled_indices]
                sampled_df = pd.concat([sampled_df, sampled_df_bin])
                
        
    # Shuffle the sampled dataframe
    sampled_df = sampled_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return sampled_df


def sample_age_beta_distribution(df, n, seed, tail='none', alpha=2, beta=5):
    np.random.seed(seed)
    n_bins = 10

    age_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform', subsample=None)
    age_bins = age_discretizer.fit_transform(df[['age']])
    df_ad_sampled = pd.DataFrame()

    total_samples = n if n % 2 == 0 else n + 1
    total_samples_per_sex = total_samples // 2

    # Generate skewed weights
    x = np.linspace(1 / (2 * n_bins), 1 - 1 / (2 * n_bins), n_bins)
    if tail == 'left':
        weights = (x**(alpha - 1) * (1 - x)**(beta - 1))
    elif tail == 'right':
        weights = ((1 - x)**(alpha - 1) * x**(beta - 1))
    else:
        raise ValueError("Invalid entry: 'tail' must be 'left' or 'right'.")

    weights /= weights.sum()

    # Initial sample distribution
    total_samples_distribution = np.round(weights * total_samples_per_sex).astype(int)
    correction = total_samples_per_sex - total_samples_distribution.sum()
    total_samples_distribution[np.argmax(weights)] += correction

    for sex in [1, 2]:
        for i in range(n_bins):
            n_samples = total_samples_distribution[i]

            # Find indices for the current bin and sex
            bin_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]

            # Adjust samples based on availability
            n_samples = min(n_samples, len(bin_indices))
            total_samples_distribution[i] = n_samples  # Update distribution based on available data

            # Sample from the bin
            if n_samples > 0:
                sampled_indices = np.random.choice(bin_indices, n_samples, replace=False)
                df_ad_sampled_bin = df.iloc[sampled_indices]
                df_ad_sampled = pd.concat([df_ad_sampled, df_ad_sampled_bin])

        # Redistribute leftover samples for the current sex
        leftover_samples = total_samples_per_sex - len(df_ad_sampled[df_ad_sampled['sex'] == sex])
        if leftover_samples > 0:
            skewed_bins = np.argsort(-weights)  # Prioritize bins based on skewed weights
            for i in skewed_bins:
                if leftover_samples <= 0:
                    break
                available_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]
                additional_samples = min(leftover_samples, len(available_indices))
                if additional_samples > 0:
                    sampled_indices = np.random.choice(available_indices, additional_samples, replace=False)
                    df_ad_sampled_bin = df.iloc[sampled_indices]
                    df_ad_sampled = pd.concat([df_ad_sampled, df_ad_sampled_bin])
                    leftover_samples -= additional_samples

    # Final adjustment to ensure total samples == n
    if len(df_ad_sampled) > n:
        df_ad_sampled = df_ad_sampled.sample(n=n, random_state=seed).reset_index(drop=True)

    # print('Sampled selected more than once:', df_ad_sampled.duplicated().sum())
    # print('Final total rows:', len(df_ad_sampled))

    return df_ad_sampled



def sample_age_one_sex(df, n, seed):
    np.random.seed(seed)  # Set the seed for numpy random number generator

    n_bins = 10  # Fixed number of bins
    
    # Discretize the age variable into bins
    age_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile', subsample=None)
    age_bins = age_discretizer.fit_transform(df[['age']])
    
    sampled_df = pd.DataFrame()
    
    base_samples_per_bin = n // n_bins
    extra_samples = n % n_bins  # Extra samples to distribute

    # Randomly decide where to add extra samples
    extra_samples_bins = np.random.choice(n_bins, extra_samples, replace=False)

    for i in range(n_bins):
        # Determine number of samples for this bin
        n_samples = base_samples_per_bin + (1 if i in extra_samples_bins else 0)
        
        # Fetch indices for current bin
        bin_indices = np.where(age_bins.flatten() == i)[0]
        
        # Sample without replacement
        sampled_indices = np.random.choice(bin_indices, n_samples, replace=True) if n_samples > 0 else []
        
        # Concatenate the samples
        if n_samples > 0:  # Check to avoid empty selections
            sampled_df_bin = df.iloc[sampled_indices]
            sampled_df = pd.concat([sampled_df, sampled_df_bin])
                
    # Shuffle the sampled dataframe
    sampled_df = sampled_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return sampled_df

# Fonction modifiée pour le sampling
def sample_age_sex_unbalance(df, n, ratio_female_to_male, seed):
    np.random.seed(seed)  # Set the seed for numpy random number generator

    n_bins = 10  # Fixed number of bins
    
    # Discretize the age variable into bins
    age_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile', subsample=None)
    age_bins = age_discretizer.fit_transform(df[['age']])
    
    sampled_df = pd.DataFrame()
    
    # Calculate total samples per sex based on the specified ratio
    total_samples_female = int(n * (ratio_female_to_male / (1 + ratio_female_to_male)))
    total_samples_male = n - total_samples_female
    
    base_samples_per_bin_female = total_samples_female // n_bins
    base_samples_per_bin_male = total_samples_male // n_bins
    
    extra_samples_female = total_samples_female % n_bins
    extra_samples_male = total_samples_male % n_bins
    
    # Randomly decide where to add extra samples for each sex
    extra_samples_bins_female = np.random.choice(n_bins, extra_samples_female, replace=False)
    extra_samples_bins_male = np.random.choice(n_bins, extra_samples_male, replace=False)

    for sex, total_samples_per_bin, extra_samples_bins in zip([2, 1], 
                                                              [base_samples_per_bin_female, base_samples_per_bin_male], 
                                                              [extra_samples_bins_female, extra_samples_bins_male]):
        for i in range(n_bins):
            # Determine number of samples for this bin
            n_samples = total_samples_per_bin + (1 if i in extra_samples_bins else 0)
            
            # Fetch indices for current bin and sex
            bin_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]
            
            # Sample without replacement
            sampled_indices = np.random.choice(bin_indices, n_samples, replace=True) if n_samples > 0 else []
            
            # Concatenate the samples
            if n_samples > 0:  # Check to avoid empty selections
                sampled_df_bin = df.iloc[sampled_indices]
                sampled_df = pd.concat([sampled_df, sampled_df_bin])
                
    # Shuffle the sampled dataframe
    sampled_df = sampled_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return sampled_df



# def sample_age_beta_distribution(df, n, seed, tail='none', alpha=2, beta=5):
#     np.random.seed(seed)

#     n_bins = 10
    
#     age_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
#     age_bins = age_discretizer.fit_transform(df[['age']])
    
#     df_ad_sampled = pd.DataFrame()
    
#     total_samples = n if n % 2 == 0 else n + 1
#     total_samples_per_sex = total_samples // 2

#     # Adjusting to use midpoints for beta distribution
#     x = np.linspace(1/(2*n_bins), 1-1/(2*n_bins), n_bins)
#     if tail == 'left':
#         weights = (x**(alpha-1) * (1-x)**(beta-1))
#     elif tail == 'right':
#         weights = ((1-x)**(alpha-1) * x**(beta-1))
#     else:
#         raise ValueError("Invalid entry: 'tail' must be 'left' or 'right'.")
        
#     weights /= weights.sum()
#     # print('Weights:', weights)
#     total_samples_distribution = np.round((weights * total_samples_per_sex)).astype(int)
#     # print('Total samples distribution:', total_samples_distribution)
#     correction = total_samples_per_sex - total_samples_distribution.sum()
#     total_samples_distribution[np.argmax(weights)] += correction
#     # print('Corrected total samples distribution:', total_samples_distribution)
#     for sex in [1, 2]:
#         for i in range(n_bins):
#             n_samples = total_samples_distribution[i]

#             bin_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]
#             sampled_indices = np.random.choice(bin_indices, n_samples, replace=True) if len(bin_indices) > 0 else []
            
#             if len(sampled_indices) > 0:
#                 df_ad_sampled_bin = df.iloc[sampled_indices]
#                 df_ad_sampled = pd.concat([df_ad_sampled, df_ad_sampled_bin])

#     # After each bin's sampling
#     print(f"Bin {i}, Sex {sex}: Requested {n_samples}, Available {len(bin_indices)}, Sampled {len(sampled_indices)}")

#     # After concatenation
#     print(f"Total sampled rows after bin {i}, sex {sex}: {len(df_ad_sampled)}")

#     # Before the final sampling
#     print(f"Total rows in df_ad_sampled before final sampling: {len(df_ad_sampled)}")


#     if total_samples > n:
#         print('n: ', n) 
#         print('total_samples: ', total_samples)
#         print(df_ad_sampled.shape)
#         df_ad_sampled = df_ad_sampled.sample(n=n, random_state=seed).reset_index(drop=True)

#     print('Sampled selected more than once:', df_ad_sampled.duplicated().sum())

#     return df_ad_sampled


# def sample_age_beta_distribution(df, n, seed, tail='none', alpha=2, beta=5):
#     np.random.seed(seed)
#     n_bins = 10

#     age_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
#     age_bins = age_discretizer.fit_transform(df[['age']])
#     df_ad_sampled = pd.DataFrame()

#     total_samples = n if n % 2 == 0 else n + 1
#     total_samples_per_sex = total_samples // 2

#     # Generate skewed weights
#     x = np.linspace(1 / (2 * n_bins), 1 - 1 / (2 * n_bins), n_bins)
#     if tail == 'left':
#         weights = (x**(alpha - 1) * (1 - x)**(beta - 1))
#     elif tail == 'right':
#         weights = ((1 - x)**(alpha - 1) * x**(beta - 1))
#     else:
#         raise ValueError("Invalid entry: 'tail' must be 'left' or 'right'.")

#     weights /= weights.sum()

#     # Calculate initial sample distribution
#     total_samples_distribution = np.round(weights * total_samples_per_sex).astype(int)
#     correction = total_samples_per_sex - total_samples_distribution.sum()
#     total_samples_distribution[np.argmax(weights)] += correction

#     for sex in [1, 2]:
#         for i in range(n_bins):
#             n_samples = total_samples_distribution[i]

#             # Find indices for the current bin and sex
#             bin_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]

#             # Adjust samples based on availability
#             n_samples = min(n_samples, len(bin_indices))
#             total_samples_distribution[i] = n_samples  # Update distribution based on available data

#             # Sample from the bin
#             if n_samples > 0:
#                 sampled_indices = np.random.choice(bin_indices, n_samples, replace=False)
#                 df_ad_sampled_bin = df.iloc[sampled_indices]
#                 df_ad_sampled = pd.concat([df_ad_sampled, df_ad_sampled_bin])

#     # Redistribute leftover samples if bins could not fulfill their allocation
#     leftover_samples = total_samples_per_sex - len(df_ad_sampled[df_ad_sampled['sex'] == sex])
#     if leftover_samples > 0:
#         skewed_bins = np.argsort(-weights)  # Prioritize bins based on skewed weights
#         for i in skewed_bins:
#             if leftover_samples <= 0:
#                 break
#             available_indices = np.where((age_bins.flatten() == i) & (df['sex'] == sex))[0]
#             additional_samples = min(leftover_samples, len(available_indices))
#             sampled_indices = np.random.choice(available_indices, additional_samples, replace=False)
#             df_ad_sampled_bin = df.iloc[sampled_indices]
#             df_ad_sampled = pd.concat([df_ad_sampled, df_ad_sampled_bin])
#             leftover_samples -= additional_samples

#     # Final adjustment to ensure total samples == n
#     if len(df_ad_sampled) > n:
#         df_ad_sampled = df_ad_sampled.sample(n=n, random_state=seed).reset_index(drop=True)

#     print('Sampled selected more than once:', df_ad_sampled.duplicated().sum())
#     print('Final total rows:', len(df_ad_sampled))

    # return df_ad_sampled
