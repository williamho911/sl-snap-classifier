#!/usr/bin/env python3
"""Test script to verify cmrs-classify setup is working."""

import asyncio
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

async def test_imports():
    """Test that all required modules can be imported."""
    try:
        print("🔍 Testing imports...")
        
        # Test core imports
        from core.config import config
        print(f"✅ Core config loaded: {config.ENVIRONMENT}")
        
        # Test database imports  
        from core.database import Base, session
        print("✅ Database modules imported")
        
        # Test model imports
        from app.models import Task, User
        print(f"✅ Models imported: {len(Base.metadata.tables)} tables found")
        
        # List tables
        for table_name in Base.metadata.tables.keys():
            print(f"  📋 {table_name}")
            
        print(f"🔗 Database URL: {config.POSTGRES_URL}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

async def test_database_connection():
    """Test database connection."""
    try:
        print("\n🔍 Testing database connection...")
        
        from core.database import session
        from sqlalchemy import text
        
        async with session() as db:
            # Test basic connection
            result = await db.execute(text("SELECT 1 as test"))
            row = result.fetchone()
            if row and row.test == 1:
                print("✅ Database connection successful")
                return True
            else:
                print("❌ Database connection failed")
                return False
                
    except Exception as e:
        print(f"❌ Database connection error: {e}")
        print("💡 Make sure PostgreSQL is running: docker-compose up -d postgresql")
        return False

async def main():
    """Run all tests."""
    print("🚀 Testing cmrs-classify setup...\n")
    
    # Test imports
    imports_ok = await test_imports()
    
    if not imports_ok:
        print("\n💥 Import tests failed. Cannot continue.")
        sys.exit(1)
    
    # Test database connection
    db_ok = await test_database_connection()
    
    if imports_ok and db_ok:
        print(f"\n🎉 All tests passed! Project is ready to run.")
        print("\nNext steps:")
        print("  1. make migrate    # Run database migrations")
        print("  2. make start      # Start the application")
    else:
        print(f"\n⚠️  Some tests failed. Check the errors above.")
        if not db_ok:
            print("   - Start database: docker-compose up -d")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())