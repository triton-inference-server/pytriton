# Copyright (c) 2022-2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for README image checks."""

import pytest

from pytriton.check.utils import verify_docker_image_in_readme_same_as_tested


@pytest.mark.parametrize("registry", ["nvcr.io", "localhost:5000"])
def test_readme_image_tag(tmp_path, registry):
    readme = tmp_path / "README.md"
    image = f"{registry}/nvidia/pytorch"
    readme.write_text(f"docker pull {image}:24.01-py3")

    verify_docker_image_in_readme_same_as_tested(readme, f"{image}:24.01-py3")
    with pytest.raises(AssertionError, match=r"24[.]01-py3 != .*24[.]02-py3"):
        verify_docker_image_in_readme_same_as_tested(readme, f"{image}:24.02-py3")
