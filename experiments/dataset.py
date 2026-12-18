from datetime import datetime
from fractions import Fraction
import io
import json
from numbers import Integral, Rational
from pathlib import Path
from typing import List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from job_server.database import get_database
from job_server.config_versioning import ConfigVersionManager, ConfigType


class mm_dataset:
    def __init__(self, *args) -> None:
        raise NotImplementedError('This class has been renamed to MMDataset')


class storage_man_swap_dataset:
    def __init__(self, *args) -> None:
        raise NotImplementedError('This class has been renamed to StorageManSwapDataset')


class floquet_storage_swap_dataset:
    def __init__(self, *args) -> None:
        raise NotImplementedError('This class has been renamed to FloquetStorageSwapDataset')


class MMDataset:
    repo_root = Path(__file__).parent.parent

    def __init__(self, filename: str, parent_path: str | Path = 'configs', text: str | None = None):
        """
        Args:
            - filename: full file name without any path prefix
            - parent_path: parent directory of the file. Can be either a string,
                in which case it's RELATIVE to the multimode repo root,
                or an ABSOLUTE Path object.
            - text: the CSV content itself (labdev values, mmlab/legacy.py): the dataset is held in memory and
                no file is read; parent_path is then only a name. """
        self.filename = filename
        if isinstance(parent_path, str):
            self.parent_path = self.repo_root / parent_path
            if text is None and not self.parent_path.exists():
                raise FileNotFoundError(f"Directory {self.parent_path} does not exist.")
        else:
            if not parent_path.is_absolute():
                raise ValueError("parent_path must be either a string relative path or an absolute Path object.")
            self.parent_path = parent_path

        self.file_path = self.parent_path / self.filename

        if text is not None:
            self.df = pd.read_csv(io.StringIO(text))
        elif self.file_path.exists():
            self.df = pd.read_csv(self.file_path)
        else:
            # create a new dataframe
            self.create_new_df()
        self.indexing_row_name = self.get_columns()[0]
        # The first column is the name of each row, this variable stores the name for the name of each row
        if 'last_update' in self.get_columns():
            self.add_timestamp = True
        else:
            self.add_timestamp = False

        self.config_type = ConfigType.MM_DATASET_BASE

    def create_new_df(self):
        raise NotImplementedError(
            "This method should be implemented in subclasses by calling self.create_new_df(column_names, rows)."
        )

    def create_new_df_from_labels(self, column_names, rows, add_timestamp=True):
        """
        Create a new DataFrame with the specified column names.

        Args:
            column_names (list): List of column names for the DataFrame.
            rows (list): List of dictionaries, where each dictionary represents a row of data.
        """
        if add_timestamp:
            column_names.append('last_update')
            for row in rows:
                row['last_update'] = datetime.now()
            self.add_timestamp = True
        else:
            self.add_timestamp = False
        self.df = pd.DataFrame(columns=column_names)
        self.df = pd.concat([self.df, pd.DataFrame(rows)], ignore_index=True)

        print("Creating or updating new csv at path:", self.filename)
        self.df.to_csv(self.file_path, index=False)

    def get_value(self, row_name, column_name):
        """
        Get the value from the DataFrame for a specific row and column.

        Args:
            row_name (str): The name of the row to look up.
            column_name (str): The name of the column to look up.

        Returns:
            The value from the DataFrame at the specified row and column.
        """
        return self.df.loc[
            self.df[self.indexing_row_name] == row_name, column_name
        ].values[0]

    def update_value(self, row_name, column_name, value):
        """
        Update the value in the DataFrame for a specific row and column.

        Args:
            row_name (str): The name of the row to update.
            column_name (str): The name of the column to update.
            value: The new value to set in the DataFrame.
        """
        self.df.loc[self.df[self.indexing_row_name] == row_name, column_name] = value
        if self.add_timestamp:
            self.df.loc[self.df[self.indexing_row_name] == row_name, 'last_update'] = (
                datetime.now()
            )

    def get_last_update(self, row_name):
        if self.add_timestamp:
            return self.get_value(row_name, 'last_update')
        return None

    def update_last_update(self, stor_name):
        if not self.add_timestamp:
            return
        self.update_value(stor_name, 'last_update', datetime.now())

    def get_columns(self):
        return self.df.columns.tolist()

    def get_all(self, row_name):
        return self.df[self.df[self.indexing_row_name] == row_name].values[0]

    def update_all(self, *args):
        """
        Update all values in the DataFrame for a specific row.
        Args:
            *args: A tuple containing the values to update in the order of the columns (excluding the timestamp).
                   The first value should be the row name, followed by values for each column.
        """
        num_cols = len(self.get_columns())
        if self.add_timestamp:
            num_cols -= 1  # Exclude the timestamp column for check
        if len(args) != num_cols:
            raise ValueError(
                f"Number of arguments must match the columns in the DataFrame: {self.df.columns.tolist()}"
            )
        for i in range(1, num_cols):
            column = self.get_columns()[i]
            self.update_value(args[0], column, args[i])
        self.update_last_update(args[0])

    def append_dataset(self, row_name, **kwargs):
        """
        Append a new row to the DataFrame. Only the row name is required;
        all other columns can be passed as keyword arguments and default to NaN.

        Args:
            row_name (str): The name for the new row (value for the indexing column).
            **kwargs: Column name/value pairs for any columns you want to set.
        """
        if (self.df[self.indexing_row_name] == row_name).any():
            raise ValueError(
                f"Row '{row_name}' already exists. Use update_value() to modify it."
            )
        new_row = {col: np.nan for col in self.df.columns}
        new_row[self.indexing_row_name] = row_name
        if self.add_timestamp:
            new_row['last_update'] = datetime.now()
        for key, value in kwargs.items():
            if key not in self.df.columns:
                raise ValueError(
                    f"Unknown column '{key}'. Valid columns: {self.df.columns.tolist()}"
                )
            new_row[key] = value
        self.df = pd.concat(
            [self.df, pd.DataFrame([new_row])], ignore_index=True
        )

    # check whether the data is up-to-date
    def is_up_to_date(self, row_name, max_time_diff=7200):
        last_update = self.get_last_update(row_name)
        # Define the format of the date string
        date_format = "%Y-%m-%d %H:%M:%S.%f"
        # Convert the string to a datetime object
        last_update_object = datetime.strptime(last_update, date_format)
        time_diff = (datetime.now() - last_update_object).total_seconds()
        return time_diff < max_time_diff

    def create_copy(self, new_filename: Optional[str] = None):
        print("No more creating copies of datasets! Instead use create_snapshot()")
    
    def create_snapshot(self):
        db = get_database()
        config_dir = str(Path(__file__).resolve().parent.parent / 'configs')
        config_manager = ConfigVersionManager(config_dir)

        # Snapshot the current station configs (based on in-memory state)
        with db.session() as session:
            version, version_path = self._snapshot_csv_from_dataframe(
                df=self.df,
                config_type=self.config_type,
                original_filename=self.filename,
                session=session,
                job_id=None,
            )
        return version_path

    def compare_with(self, other_dataset):
        """
        Compare the current dataset with another dataset and identify differences.

        This method iterates through the rows of the current dataset (`self.df`) and compares
        each row with the corresponding row in the `other_dataset` based on the indexing_row_name column.
        It identifies differences in column values between the two datasets and returns a list
        of discrepancies.

        Args:
            other_dataset: An instance of the same dataset class containing a DataFrame (`df`)
                   to compare against.

        Returns:
            list: A list of dictionaries, where each dictionary represents a difference. Each
              dictionary contains the following keys:
              - whatever indexing_row_name is: The identifier of the row being compared.
              - 'column': The column where the difference was found, or 'all' if the row
                      exists in `self` but is missing in `other_dataset`.
              - 'self_value': The value in the current dataset.
              - 'other_value': The value in the other dataset, or 'missing' if the row
                       does not exist in `other_dataset`.

        Example:
            differences = dataset1.compare_with(dataset2)
            for diff in differences:
            print(diff)
        """
        differences = []
        for _, row in self.df.iterrows():
            row_name = row[self.indexing_row_name]
            if row_name in other_dataset.df[self.indexing_row_name].values:
                other_row = other_dataset.df[
                    other_dataset.df[self.indexing_row_name] == row_name
                ].iloc[0]
                for column in self.df.columns:
                    if row[column] != other_row[column]:
                        differences.append(
                            {
                                self.indexing_row_name: row_name,
                                'column': column,
                                'self_value': row[column],
                                'other_value': other_row[column],
                            }
                        )
            else:
                differences.append(
                    {
                        self.indexing_row_name: row_name,
                        'column': 'all',
                        'self_value': 'exists',
                        'other_value': 'missing',
                    }
                )
        return differences


class StorageManSwapDataset(MMDataset):
    def __init__(self, filename='man1_storage_swap_dataset.csv', parent_path='configs', text: str | None = None):
        super().__init__(filename=filename, parent_path=parent_path, text=text)
        self.config_type = ConfigType.MAN1_STORAGE_SWAP
        self._ensure_polynomial_columns()

    def _ensure_polynomial_columns(self):
        """Add polynomial coefficient columns if they don't exist (for backward compatibility)."""
        poly_cols = [
            'bs_rate_coeffs_g', 'bs_rate_coeffs_e',
            'freq_coeffs_g', 'freq_coeffs_e',
            'gain_range_g', 'gain_range_e',
            'joint_parity',
            'dr_ac_stark_rate',   # dual rail pair idle rotation rate (MHz)
            'dr_jp_phase',        # dual rail JP-induced phase shifts (JSON dict, degrees)
        ]
        for col in poly_cols:
            if col not in self.df.columns:
                self.df[col] = ''

    def create_new_df(self):
        column_names = [
            'stor_name',
            'freq (MHz)',
            'precision (MHz)',
            'pi (mus)',
            'h_pi (mus)',
            'gain (DAC units)',
            # Polynomial fit coefficients (JSON-encoded arrays)
            'bs_rate_coeffs_g',
            'bs_rate_coeffs_e',
            'freq_coeffs_g',
            'freq_coeffs_e',
            # Valid gain range for polynomial fits [min, max]
            'gain_range_g',
            'gain_range_e',
        ]

        rows = []
        for idx in range(1, 13, 1):
            row = {
                'stor_name': 'M1-S' + str(idx),
                'freq (MHz)': -1,
                'precision (MHz)': -1,
                'pi (mus)': -1,
                'h_pi (mus)': -1,
                'gain (DAC units)': -1,
                'bs_rate_coeffs_g': '',
                'bs_rate_coeffs_e': '',
                'freq_coeffs_g': '',
                'freq_coeffs_e': '',
                'gain_range_g': '',
                'gain_range_e': '',
            }
            rows.append(row)

        # also add for the manipulate
        row = {
            'stor_name': 'M1',
            'freq (MHz)': -1,
            'precision (MHz)': -1,
            'pi (mus)': -1,
            'h_pi (mus)': -1,
            'gain (DAC units)': -1,
            'bs_rate_coeffs_g': '',
            'bs_rate_coeffs_e': '',
            'freq_coeffs_g': '',
            'freq_coeffs_e': '',
            'gain_range_g': '',
            'gain_range_e': '',
        }
        rows.append(row)
        self.create_new_df_from_labels(column_names, rows, add_timestamp=True)

    # fetch the data from the csv file
    def get_freq(self, stor_name):
        return self.get_value(stor_name, 'freq (MHz)')

    def get_precision(self, stor_name):
        return self.get_value(stor_name, 'precision (MHz)')

    def get_pi(self, stor_name):
        return self.get_value(stor_name, 'pi (mus)')

    def get_h_pi(self, stor_name):
        return self.get_value(stor_name, 'h_pi (mus)')

    def get_gain(self, stor_name):
        return int(self.get_value(stor_name, 'gain (DAC units)'))

    @staticmethod
    def multiphoton_swap_name(stor_name, 
                              photon_number):
        """
        Return the ds_storage row used by an N-photon full swap.

        The historical row remains the source of truth for N=1. 
        Extra photon-number calibrations have the convention with the
        suffix {stor_name}@N{photon_nunmber}. e.g.,
            - ``M1-S5@N2`` and ``M1-S5@N3``.
        """
        if isinstance(photon_number, bool) or not isinstance(photon_number, Integral):
            raise TypeError("photon_number must be an integer")
        photon_number = int(photon_number)
        if photon_number < 1:
            raise ValueError("photon_number must be at least one")
        stor_name = str(stor_name)
        if not stor_name.startswith("M1-S") or not stor_name.removeprefix("M1-S").isdigit():
            raise ValueError("stor_name must be an unsuffixed M1-storage row such as 'M1-S5'")
        if photon_number == 1:
            return stor_name
        return f"{stor_name}@N{photon_number}"

    def has_row(self, 
                row_name):
        """
        Return whether ``row_name`` exists in this in-memory dataset.
        """
        return bool((self.df[self.indexing_row_name] == row_name).any())

    def initialize_multiphoton_swap(self,
                                    stor_name,
                                    photon_number,
                                    overwrite=False,
                                    fields=None):
        """
        Initialize an N-photon swap row from the legacy N=1 row.

        This only changes the in-memory dataframe.  The caller decides when
        to create a CFG-M1 snapshot.  Existing N>1 rows are preserved unless
        ``overwrite=True``.  ``fields`` may contain any subset of
        ``freq``, ``precision``, ``pi``, ``h_pi``, and ``gain``.
        """
        target_name = self.multiphoton_swap_name(stor_name, photon_number)

        field_columns = {
            'freq': 'freq (MHz)',
            'precision': 'precision (MHz)',
            'pi': 'pi (mus)',
            'h_pi': 'h_pi (mus)',
            'gain': 'gain (DAC units)',
        }
        
        if fields is None:
            fields = tuple(field_columns)
        
        fields = tuple(fields)
        unknown_fields = set(fields) - set(field_columns)
        if unknown_fields:
            raise ValueError(f"unknown multiphoton swap initialization fields: {sorted(unknown_fields)}")
        if target_name == str(stor_name):
            return target_name
        if self.has_row(target_name) and not overwrite:
            return target_name
        scalar_columns = tuple(field_columns[field] for field in fields)
        copied_values = {
            column: self.get_value(stor_name, column)
            for column in scalar_columns
        }
        if self.has_row(target_name):
            for column, value in copied_values.items():
                self.update_value(target_name, column, value)
        else:
            self.append_dataset(target_name, **copied_values)
        return target_name

    # update the data in the csv file
    def update_freq(self, stor_name, freq):
        self.update_value(stor_name, 'freq (MHz)', freq)

    def update_precision(self, stor_name, precision):
        self.update_value(stor_name, 'precision (MHz)', precision)

    def update_pi(self, stor_name, pi):
        self.update_value(stor_name, 'pi (mus)', pi)

    def update_h_pi(self, stor_name, h_pi):
        self.update_value(stor_name, 'h_pi (mus)', h_pi)

    def update_gain(self, stor_name, gain):
        self.update_value(stor_name, 'gain (DAC units)', int(gain))
        # self.df['gain (DAC units)'] = self.df['gain (DAC units)'].astype(int)

    # Polynomial coefficient accessors
    def get_bs_rate_coeffs(self, stor_name: str, qubit_state: str = 'g') -> np.ndarray | None:
        """
        Get beamsplitter rate vs gain polynomial coefficients.

        Args:
            stor_name: Storage mode name (e.g., 'M1-S1')
            qubit_state: 'g' or 'e' qubit state

        Returns:
            numpy array of coefficients [c_n, ..., c_1, c_0] compatible with np.polyval,
            or None if not set
        """
        col_name = f'bs_rate_coeffs_{qubit_state}'
        value = self.get_value(stor_name, col_name)
        if value is None or value == '' or value == '[]' or (isinstance(value, float) and np.isnan(value)):
            return None
        return np.array(json.loads(value))

    def get_freq_coeffs(self, stor_name: str, qubit_state: str = 'g') -> np.ndarray | None:
        """Get frequency vs gain polynomial coefficients."""
        col_name = f'freq_coeffs_{qubit_state}'
        value = self.get_value(stor_name, col_name)
        if value is None or value == '' or value == '[]' or (isinstance(value, float) and np.isnan(value)):
            return None
        return np.array(json.loads(value))

    def update_bs_rate_coeffs(self, stor_name: str, coeffs: np.ndarray, qubit_state: str = 'g'):
        """
        Store beamsplitter rate vs gain polynomial coefficients.

        Args:
            stor_name: Storage mode name
            coeffs: numpy array of coefficients in np.polyfit output order [c_n, ..., c_1, c_0]
            qubit_state: 'g' or 'e'
        """
        col_name = f'bs_rate_coeffs_{qubit_state}'
        json_str = json.dumps(coeffs.tolist())
        self.update_value(stor_name, col_name, json_str)

    def update_freq_coeffs(self, stor_name: str, coeffs: np.ndarray, qubit_state: str = 'g'):
        """Store frequency vs gain polynomial coefficients."""
        col_name = f'freq_coeffs_{qubit_state}'
        json_str = json.dumps(coeffs.tolist())
        self.update_value(stor_name, col_name, json_str)

    def get_gain_range(self, stor_name: str, qubit_state: str = 'g') -> Tuple[float, float] | None:
        """
        Get the valid gain range for polynomial fits.

        Returns:
            Tuple (gain_min, gain_max) or None if not set
        """
        col_name = f'gain_range_{qubit_state}'
        value = self.get_value(stor_name, col_name)
        if value is None or value == '' or value == '[]' or (isinstance(value, float) and np.isnan(value)):
            return None
        range_list = json.loads(value)
        return (float(range_list[0]), float(range_list[1]))

    def update_gain_range(self, stor_name: str, gain_min: float, gain_max: float, qubit_state: str = 'g'):
        """
        Store the valid gain range for polynomial fits.

        Args:
            stor_name: Storage mode name
            gain_min: Minimum gain value used for fitting
            gain_max: Maximum gain value used for fitting
            qubit_state: 'g' or 'e'
        """
        col_name = f'gain_range_{qubit_state}'
        json_str = json.dumps([float(gain_min), float(gain_max)])
        self.update_value(stor_name, col_name, json_str)

    def _check_gain_range(self, stor_name: str, gain: float, qubit_state: str):
        """Check if gain is within valid range and warn if not."""
        gain_range = self.get_gain_range(stor_name, qubit_state)
        if gain_range is not None:
            gain_min, gain_max = gain_range
            if gain < gain_min or gain > gain_max:
                warnings.warn(
                    f"Gain {gain} is outside valid range [{gain_min}, {gain_max}] "
                    f"for {stor_name} ({qubit_state} state)",
                    UserWarning
                )

    def get_bs_rate_at_gain(self, stor_name: str, gain: float, qubit_state: str = 'g') -> float | None:
        """Evaluate beamsplitter rate polynomial at given gain. Warns if gain is outside valid range."""
        coeffs = self.get_bs_rate_coeffs(stor_name, qubit_state)
        if coeffs is None:
            return None
        self._check_gain_range(stor_name, gain, qubit_state)
        return float(np.polyval(coeffs, gain))

    def get_freq_at_gain(self, stor_name: str, gain: float, qubit_state: str = 'g') -> float | None:
        """Evaluate frequency polynomial at given gain. Warns if gain is outside valid range."""
        coeffs = self.get_freq_coeffs(stor_name, qubit_state)
        if coeffs is None:
            return None
        self._check_gain_range(stor_name, gain, qubit_state)
        return float(np.polyval(coeffs, gain))

    def _find_gain_from_poly(
        self, coeffs: np.ndarray, target_value: float, stor_name: str, qubit_state: str
    ) -> float | None:
        """
        Find gain value that produces the target value from a polynomial.
        Solves: poly(gain) = target_value

        Returns the real root within the valid gain range, or None if not found.
        """
        # Subtract target from polynomial: poly(x) - target = 0
        shifted_coeffs = coeffs.copy()
        shifted_coeffs[-1] -= target_value

        # Find roots
        roots = np.roots(shifted_coeffs)

        # Filter for real roots (small imaginary part)
        real_roots = roots[np.abs(roots.imag) < 1e-10].real

        if len(real_roots) == 0:
            warnings.warn(
                f"No real solution found for target value {target_value} for {stor_name} ({qubit_state} state)",
                UserWarning
            )
            return None

        # Filter roots within valid gain range if available
        gain_range = self.get_gain_range(stor_name, qubit_state)
        if gain_range is not None:
            gain_min, gain_max = gain_range
            valid_roots = real_roots[(real_roots >= gain_min) & (real_roots <= gain_max)]
            if len(valid_roots) == 0:
                # Return closest root but warn
                closest_root = real_roots[np.argmin(np.abs(real_roots - (gain_min + gain_max) / 2))]
                warnings.warn(
                    f"No solution within valid gain range [{gain_min}, {gain_max}] for {stor_name} ({qubit_state} state). "
                    f"Returning closest root: {closest_root:.1f}",
                    UserWarning
                )
                return float(closest_root)
            return float(valid_roots[0])

        # No gain range defined, return first positive root if any
        positive_roots = real_roots[real_roots > 0]
        if len(positive_roots) > 0:
            return float(positive_roots[0])
        return float(real_roots[0])

    def get_gain_at_bs_rate(self, stor_name: str, bs_rate: float, qubit_state: str = 'g') -> int | None:
        """
        Find the gain that produces a given beamsplitter rate.

        Args:
            stor_name: Storage mode name (e.g., 'M1-S1')
            bs_rate: Target beamsplitter rate (MHz)
            qubit_state: 'g' or 'e' qubit state

        Returns:
            Gain value (integer), or None if coefficients not set
        """
        coeffs = self.get_bs_rate_coeffs(stor_name, qubit_state)
        if coeffs is None:
            return None
        gain = self._find_gain_from_poly(coeffs, bs_rate, stor_name, qubit_state)
        return int(round(gain)) if gain is not None else None

    def get_gain_at_freq(self, stor_name: str, freq: float, qubit_state: str = 'g') -> int | None:
        """
        Find the gain that produces a given frequency.

        Args:
            stor_name: Storage mode name (e.g., 'M1-S1')
            freq: Target frequency (MHz)
            qubit_state: 'g' or 'e' qubit state

        Returns:
            Gain value (integer), or None if coefficients not set
        """
        coeffs = self.get_freq_coeffs(stor_name, qubit_state)
        if coeffs is None:
            return None
        gain = self._find_gain_from_poly(coeffs, freq, stor_name, qubit_state)
        return int(round(gain)) if gain is not None else None

    def get_joint_parity(self, stor_name: str) -> List[float] | None:
        """
        Get joint parity pulse parameters for a storage mode.

        Args:
            stor_name: Storage mode name (e.g., 'M1-S1')

        Returns:
            List [freq_bs, gain, pi_length*2, wait_time] or None if not set
        """
        value = self.get_value(stor_name, 'joint_parity')
        if value is None or value == '' or value == '[]' or (isinstance(value, float) and np.isnan(value)):
            return None
        return json.loads(value)

    def update_joint_parity(
        self, stor_name: str, freq_bs: float, gain: int, length: float, wait_time: float
    ):
        """
        Store joint parity pulse parameters.

        Args:
            stor_name: Storage mode name (e.g., 'M1-S1')
            freq_bs: Beam splitter frequency (MHz)
            gain: Gain (DAC units)
            length: Pulse length, typically pi_length*2 (us)
            wait_time: Wait time after pulse (us)
        """
        params = [float(freq_bs), int(gain), float(length), float(wait_time)]
        json_str = json.dumps(params)
        self.update_value(stor_name, 'joint_parity', json_str)

    # --- Dual Rail Pair Phase Tracking ---

    @staticmethod
    def pair_name(swap_idx: int, parity_idx: int) -> str:
        """Build canonical pair name from storage indices, e.g. pair_name(3, 1) -> 'S1-S3'.
        Always sorted so S_i-S_j with i < j regardless of swap/parity assignment."""
        lo, hi = sorted((swap_idx, parity_idx))
        return f'S{lo}-S{hi}'

    # Columns that store numeric values and need -1 defaults (not empty string)
    NUMERIC_COLUMNS = {'freq (MHz)', 'precision (MHz)', 'pi (mus)', 'h_pi (mus)', 'gain (DAC units)'}

    def ensure_pair_row(self, pair_name: str):
        """Ensure a dual rail pair row exists (e.g., 'S1-S3'). Creates with defaults if missing."""
        if pair_name not in self.df[self.indexing_row_name].values:
            new_row = {}
            for col in self.df.columns:
                if col in self.NUMERIC_COLUMNS:
                    new_row[col] = -1
                else:
                    new_row[col] = ''
            new_row[self.indexing_row_name] = pair_name
            self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)

    def get_dr_ac_stark_rate(self, pair_name: str) -> float | None:
        """
        Get the AC Stark idle rotation rate for a dual rail pair.

        Args:
            pair_name: Pair name (e.g., 'S1-S3')

        Returns:
            Rate in MHz, or None if not set
        """
        self.ensure_pair_row(pair_name)
        value = self.get_value(pair_name, 'dr_ac_stark_rate')
        if value is None or value == '' or (isinstance(value, float) and np.isnan(value)):
            return None
        return float(value)

    def update_dr_ac_stark_rate(self, pair_name: str, rate: float):
        """
        Store the AC Stark idle rotation rate for a dual rail pair.

        Args:
            pair_name: Pair name (e.g., 'S1-S3')
            rate: Rotation rate in MHz (e.g., -0.05)
        """
        self.ensure_pair_row(pair_name)
        self.update_value(pair_name, 'dr_ac_stark_rate', float(rate))

    def get_dr_jp_phase(self, pair_name: str) -> dict | None:
        """
        Get the JP-induced phase shift dictionary for a dual rail pair.

        The dict maps source pair name -> phase shift in degrees that this
        pair accumulates when a joint parity measurement is performed on the
        source pair. Includes self-interaction.

        Args:
            pair_name: Pair name identifying the affected pair (e.g., 'S1-S3')

        Returns:
            Dict, e.g. {'S1-S3': 10.5, 'S2-S4': -3.2, 'S6-S7': 1.1},
            or None if not set
        """
        self.ensure_pair_row(pair_name)
        value = self.get_value(pair_name, 'dr_jp_phase')
        if value is None or value == '' or value == '{}' or (isinstance(value, float) and np.isnan(value)):
            return None
        return json.loads(value)

    def update_dr_jp_phase(self, pair_name: str, phase_dict: dict):
        """
        Store the JP-induced phase shift dictionary for a dual rail pair.

        Args:
            pair_name: Pair name identifying the affected pair (e.g., 'S1-S3')
            phase_dict: Dict mapping source pair name -> phase shift in degrees
                        e.g., {'S1-S3': 10.5, 'S2-S4': -3.2, 'S6-S7': 1.1}
        """
        self.ensure_pair_row(pair_name)
        json_str = json.dumps(phase_dict)
        self.update_value(pair_name, 'dr_jp_phase', json_str)


class FloquetStorageSwapDataset(MMDataset):
    def __init__(self, filename='floquet_storage_swap_dataset.csv', parent_path='configs', text: str | None = None):
        super().__init__(filename=filename, parent_path=parent_path, text=text)
        self.config_type = ConfigType.FLOQUET_STORAGE_SWAP

        # Backfill gaussian-waveform columns for CSVs written before gauss support.
        # The defaults reproduce the legacy flat_top behaviour exactly, so older
        # config files load byte-for-byte unchanged. Self-healing: this no-ops once
        # the columns are present.
        _wf_defaults = {'waveform': 'flat_top', 'gauss_sigma (mus)': -1.0, 'gauss_n_sigma': 4}
        _added = False
        for _col, _val in _wf_defaults.items():
            if _col not in self.df.columns:
                self.df[_col] = _val
                _added = True
        # Keep 'last_update' as the final column: update_all()/get_all() rely on the
        # timestamp being last. df[col]=... appends at the end, so re-pin it.
        if _added and 'last_update' in self.df.columns:
            _ordered = [c for c in self.df.columns if c != 'last_update'] + ['last_update']
            self.df = self.df[_ordered]

    def create_new_df(self):
        column_names = [
            'stor_name',
            'pi_frac',  # this pulse implements a pi / pi_frac pulse
            'freq (MHz)',
            'gain (DAC units)',
            'len (mus)',
            'ramp_sigma (mus)',
        ]
        for idx in range(1, 8, 1):
            column_names.append(
                'phase_from_M1-S' + str(idx) + ' (deg)'
            )  # phase of the pulse on M1-Sx
        # gaussian-waveform support; defaults reproduce legacy flat_top behaviour
        column_names += ['waveform', 'gauss_sigma (mus)', 'gauss_n_sigma']

        rows = []
        for idx in range(1, 8, 1):
            row = {
                'stor_name': 'M1-S' + str(idx),
                'pi_frac': -1,
                'freq (MHz)': -1.0,
                'gain (DAC units)': -1,
                'len (mus)': -1.0,
                'ramp_sigma (mus)': -1,
            }
            for i in range(1, 8, 1):
                row['phase_from_M1-S' + str(i) + ' (deg)'] = 0.0
            row['waveform'] = 'flat_top'
            row['gauss_sigma (mus)'] = -1.0
            row['gauss_n_sigma'] = 4
            rows.append(row)

        self.create_new_df_from_labels(column_names, rows, add_timestamp=True)

    # fetch the data from the csv file
    def get_freq(self, stor_name):
        return self.get_value(stor_name, 'freq (MHz)')

    def get_pi_frac(self, stor_name):
        return self.get_value(stor_name, 'pi_frac')

    def get_len(self, stor_name):
        return self.get_value(stor_name, 'len (mus)')

    def get_gain(self, stor_name):
        return int(self.get_value(stor_name, 'gain (DAC units)'))

    def get_ramp_sigma(self, stor_name):
        return self.get_value(stor_name, 'ramp_sigma (mus)')

    def get_phase_from(self, stor_name, from_stor_name):
        return self.get_value(stor_name, f'phase_from_{from_stor_name} (deg)')

    # update the data in the csv file
    def update_freq(self, stor_name, freq):
        self.update_value(stor_name, 'freq (MHz)', freq)

    def update_pi_frac(self, stor_name, pi_frac):
        self.update_value(stor_name, 'pi_frac', pi_frac)

    def update_len(self, stor_name, length):
        self.update_value(stor_name, 'len (mus)', length)

    def update_gain(self, stor_name, gain):
        self.update_value(stor_name, 'gain (DAC units)', int(gain))
        # self.df['gain (DAC units)'] = self.df['gain (DAC units)'].astype(int)

    def update_ramp_sigma(self, stor_name, ramp_sigma):
        self.update_value(stor_name, 'ramp_sigma (mus)', ramp_sigma)

    def update_phase_from(self, stor_name, from_stor_name, phase):
        self.update_value(stor_name, f'phase_from_{from_stor_name} (deg)', phase)

    # --- gaussian-waveform support ---------------------------------------
    def get_waveform(self, stor_name):
        return self.get_value(stor_name, 'waveform')

    def update_waveform(self, stor_name, waveform):
        self.update_value(stor_name, 'waveform', waveform)

    def get_gauss_sigma(self, stor_name):
        return float(self.get_value(stor_name, 'gauss_sigma (mus)'))

    def update_gauss_sigma(self, stor_name, sigma):
        self.update_value(stor_name, 'gauss_sigma (mus)', sigma)

    def get_gauss_n_sigma(self, stor_name):
        return int(self.get_value(stor_name, 'gauss_n_sigma'))

    def update_gauss_n_sigma(self, stor_name, n_sigma):
        self.update_value(stor_name, 'gauss_n_sigma', int(n_sigma))

    def get_pulse_envelope(self, stor_name):
        """
        (style, sigma_us, total_length_us) for this mode's current waveform.
        Used in prepulse_creator2

        gauss  -> ('gauss', gauss_sigma, gauss_sigma * gauss_n_sigma)
        preload_flattop -> ('preload_flattop', ramp_sigma, flat length)
        else   -> ('flat_top', ramp_sigma, len)   (legacy behaviour)
        """
        waveform = self.get_waveform(stor_name)
        if waveform in ('gauss', 'gaussian', 'arb'):
            sigma = self.get_gauss_sigma(stor_name)
            return 'gauss', sigma, sigma * self.get_gauss_n_sigma(stor_name)
        if waveform == 'preload_flattop':
            return 'preload_flattop', self.get_ramp_sigma(stor_name), self.get_len(stor_name)
        return 'flat_top', self.get_ramp_sigma(stor_name), self.get_len(stor_name)

    def import_from_swap_dataset(
        self,
        stor_man_ds: StorageManSwapDataset,
        gain_div: int | List[int],
        pi_div: int | List[int]
    ):
        """
        Import the frequency, gain and pulse length from the pi/hpi swap dataset
        Freq is directly copied for all 7 modes
        gain is copied and divided by gain_div
        length is the pi pulse length divided by pi_div
        pi_frac is the product of the gain and pi divisions
        These can be either lists of integers or an integer applied to all modes
        """
        if isinstance(gain_div, int):
            gain_div = [gain_div] * 7
        if isinstance(pi_div, int):
            pi_div = [pi_div] * 7

        for stor_name in range(1, 8):
            stor_name_str = 'M1-S' + str(stor_name)
            orig_freq = stor_man_ds.get_freq(stor_name_str)
            orig_gain = stor_man_ds.get_gain(stor_name_str)
            orig_pi = stor_man_ds.get_pi(stor_name_str)
            self.update_freq(stor_name_str, orig_freq)
            self.update_gain(stor_name_str, orig_gain // gain_div[stor_name-1])
            self.update_len(stor_name_str, orig_pi / pi_div[stor_name-1])
            self.update_pi_frac(stor_name_str, gain_div[stor_name-1] * pi_div[stor_name-1])

