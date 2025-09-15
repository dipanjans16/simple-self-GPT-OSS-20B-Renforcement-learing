#!/usr/bin/env python3
"""
Docker setup and management for safe code execution
"""

import docker
import tempfile
import os
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class SafeCodeExecutor:
    """Enhanced safe code execution with better error handling and resource limits"""

    def __init__(self,
                 docker_image: str = "python:3.9-slim",
                 timeout: int = 30,
                 memory_limit: str = "512m",
                 cpu_quota: int = 50000):
        """
        Initialize the safe code executor

        Args:
            docker_image: Docker image to use for execution
            timeout: Maximum execution time in seconds
            memory_limit: Memory limit for container
            cpu_quota: CPU quota (50000 = 0.5 CPU)
        """
        self.docker_image = docker_image
        self.timeout = timeout
        self.memory_limit = memory_limit
        self.cpu_quota = cpu_quota

        try:
            self.docker_client = docker.from_env()
            self._setup_docker_environment()
        except Exception as e:
            logger.error(f"Failed to initialize Docker client: {e}")
            raise

    def _setup_docker_environment(self):
        """Setup Docker environment with required packages"""
        logger.info("Setting up Docker environment...")

        # Check if image exists
        try:
            self.docker_client.images.get(self.docker_image)
            logger.info(f"Docker image {self.docker_image} found")
        except docker.errors.ImageNotFound:
            logger.info(f"Pulling Docker image {self.docker_image}")
            self.docker_client.images.pull(self.docker_image)

        # Create a custom image with additional packages if needed
        self._create_enhanced_image()

    def _create_enhanced_image(self):
        """Create an enhanced image with additional packages for code execution"""
        dockerfile_content = f"""
FROM {self.docker_image}

# Install additional packages that might be commonly used
RUN pip install --no-cache-dir numpy pandas matplotlib seaborn requests beautifulsoup4 lxml

# Create a non-root user for security
RUN useradd -m -u 1000 coderunner
USER coderunner
WORKDIR /home/coderunner

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
"""

        enhanced_image_name = f"{self.docker_image.replace(':', '-')}-enhanced"

        try:
            # Check if enhanced image already exists
            self.docker_client.images.get(enhanced_image_name)
            logger.info(f"Enhanced image {enhanced_image_name} already exists")
            self.docker_image = enhanced_image_name
        except docker.errors.ImageNotFound:
            logger.info(f"Building enhanced image {enhanced_image_name}")

            # Create temporary directory for build context
            with tempfile.TemporaryDirectory() as temp_dir:
                dockerfile_path = os.path.join(temp_dir, "Dockerfile")
                with open(dockerfile_path, 'w') as f:
                    f.write(dockerfile_content)

                # Build the image
                try:
                    image, logs = self.docker_client.images.build(
                        path=temp_dir,
                        tag=enhanced_image_name,
                        rm=True
                    )
                    self.docker_image = enhanced_image_name
                    logger.info(f"Successfully built enhanced image: {enhanced_image_name}")
                except Exception as e:
                    logger.warning(f"Failed to build enhanced image, using base image: {e}")

    def execute_code(self, code: str, working_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute Python code in a secure Docker container

        Args:
            code: Python code to execute
            working_dir: Optional working directory for execution

        Returns:
            Dictionary containing execution results
        """
        # Validate code length
        if len(code) > 10000:  # Reasonable limit
            return {
                'exit_code': -1,
                'stdout': '',
                'stderr': 'Code too long (>10000 characters)',
                'executed': False,
                'timeout': False,
                'error': 'Code length exceeded limit'
            }

        # Create temporary file for code
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name

        container = None
        try:
            # Prepare volume mount
            volumes = {
                os.path.dirname(temp_file): {
                    'bind': '/code',
                    'mode': 'ro'
                }
            }

            # Add working directory if specified
            if working_dir and os.path.exists(working_dir):
                volumes[working_dir] = {
                    'bind': '/workspace',
                    'mode': 'rw'
                }

            # Run container
            container = self.docker_client.containers.run(
                self.docker_image,
                f"python /code/{os.path.basename(temp_file)}",
                volumes=volumes,
                working_dir='/workspace' if working_dir else '/home/coderunner',
                detach=True,
                mem_limit=self.memory_limit,
                cpu_period=100000,
                cpu_quota=self.cpu_quota,
                network_disabled=True,  # Disable network for security
                read_only=True,  # Make filesystem read-only
                security_opt=['no-new-privileges'],  # Security hardening
                user='1000:1000' if 'enhanced' in self.docker_image else None
            )

            # Wait for execution
            try:
                result = container.wait(timeout=self.timeout)
                exit_code = result['StatusCode']
            except Exception:
                # Timeout occurred
                container.kill()
                container.wait()
                return {
                    'exit_code': -1,
                    'stdout': '',
                    'stderr': f'Execution timed out after {self.timeout} seconds',
                    'executed': False,
                    'timeout': True,
                    'error': 'Timeout'
                }

            # Get logs
            stdout = container.logs(stdout=True, stderr=False).decode('utf-8', errors='replace')
            stderr = container.logs(stdout=False, stderr=True).decode('utf-8', errors='replace')

            return {
                'exit_code': exit_code,
                'stdout': stdout,
                'stderr': stderr,
                'executed': True,
                'timeout': False,
                'error': None if exit_code == 0 else 'Non-zero exit code'
            }

        except docker.errors.ContainerError as e:
            return {
                'exit_code': e.exit_status,
                'stdout': '',
                'stderr': f'Container error: {str(e)}',
                'executed': False,
                'timeout': False,
                'error': 'ContainerError'
            }
        except Exception as e:
            return {
                'exit_code': -1,
                'stdout': '',
                'stderr': f'Execution error: {str(e)}',
                'executed': False,
                'timeout': False,
                'error': str(e)
            }
        finally:
            # Cleanup
            if container:
                try:
                    container.remove(force=True)
                except Exception as e:
                    logger.warning(f"Failed to remove container: {e}")

            if os.path.exists(temp_file):
                os.unlink(temp_file)

    def test_execution(self):
        """Test the execution environment"""
        test_code = """
import sys
print(f"Python version: {sys.version}")
print("Hello from secure Docker environment!")

# Test some basic operations
numbers = [1, 2, 3, 4, 5]
print(f"Sum of {numbers}: {sum(numbers)}")

# Test imports
try:
    import numpy as np
    print("NumPy available")
except ImportError:
    print("NumPy not available")

try:
    import pandas as pd
    print("Pandas available")
except ImportError:
    print("Pandas not available")
"""

        result = self.execute_code(test_code)
        logger.info("Test execution result:")
        logger.info(f"Exit code: {result['exit_code']}")
        logger.info(f"Stdout: {result['stdout']}")
        if result['stderr']:
            logger.info(f"Stderr: {result['stderr']}")

        return result

def setup_docker_environment():
    """Setup and test Docker environment for code execution"""
    try:
        executor = SafeCodeExecutor()
        test_result = executor.test_execution()

        if test_result['exit_code'] == 0:
            logger.info("Docker environment setup successful!")
            return executor
        else:
            logger.error("Docker environment test failed!")
            return None
    except Exception as e:
        logger.error(f"Failed to setup Docker environment: {e}")
        return None

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    executor = setup_docker_environment()

    if executor:
        print("Docker environment is ready for code execution!")
    else:
        print("Failed to setup Docker environment. Please check Docker installation.")